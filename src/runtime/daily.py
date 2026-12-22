"""The two daily jobs of the bot.

  morning   08:30 New York (usually 14:30 in Germany): fetch the news of the night,
            rank 1,500 companies, write down the orders for the opening auction
  evening   after 16:20 New York: settle the orders at the official prices, value the
            account and prepare a provisional plan in case the morning run fails

Orders are always written down before the auction they are filled in. That is what
makes the paper account an honest test.
"""
from __future__ import annotations

import gc
import json
from functools import lru_cache

import numpy as np
import pandas as pd

import config
from src import machine
from src.data import calendar, names, refresh
from src.explain import reasons
from src.features import model_input, news_features, panel
from src.features.text_encoder import EncodedStore
from src.german import euro, percent
from src.model import ranking, table
from src.portfolio import settings, simulator
from src.portfolio.backtest import score_of
from src.runtime import paper
from src.runtime.paper import CORE, LEVERED
from src.storage import db

LIVE = config.DATA_DIR / "live"
SMALLEST = 0.50                                  # orders below 50 cents are not worth sending
LABEL = {CORE: "S&P-500-ETF", LEVERED: "S&P-500-ETF mit Hebel"}


# ---------------------------------------------------------------- prices ----

@lru_cache(maxsize=4096)
def _history(symbol: str) -> pd.DataFrame | None:
    """Adjusted opening and closing prices and the traded value per day."""
    try:
        f = db.read_prices(symbol)
    except FileNotFoundError:
        return None
    k = panel._adjustment(f)
    ac = f["close"].to_numpy(float) * k
    ao = f["open"].to_numpy(float) * k
    return pd.DataFrame({"ao": np.where(ao > 0, ao, ac), "ac": ac, "px": f["close"].to_numpy(float),
                         "dvol": f["close"].to_numpy(float) * f["volume"].to_numpy(float)}, index=f.index)


def _close(symbol: str, day) -> float:
    """Last adjusted close on or before `day`."""
    h = _history(symbol)
    h = h[h.index <= pd.Timestamp(day)] if h is not None else None
    return float(h["ac"].iloc[-1]) if h is not None and len(h) else float("nan")


def quote(symbol: str, day: pd.Timestamp, since: str | None) -> paper.Quote:
    """Prices of one day; `since` = day of the close at which a position was last valued."""
    h = _history(symbol)
    if h is None:
        return paper.Quote(np.nan, np.nan, np.nan)
    before = h[h.index < day]
    prev = _close(symbol, since) if since else (float(before["ac"].iloc[-1]) if len(before) else np.nan)
    if day not in h.index:
        return paper.Quote(prev, np.nan, np.nan)
    return paper.Quote(prev, float(h.at[day, "ao"]), float(h.at[day, "ac"]), float(before["dvol"].iloc[-63:].mean()))


def _rate(day: pd.Timestamp) -> float:
    return float(simulator.money_market(pd.DatetimeIndex([day]))[0])


# --------------------------------------------------------------- evening ----

def settle(log=print, path=paper.DB) -> int:
    """Book every finished trading day since the last booking. Returns the number of days."""
    _history.cache_clear()
    s = settings.load()
    state = paper.load_state(path, s.start_capital)
    orders = paper.open_orders(path)
    if state.day is None and orders.empty:
        return 0
    first = pd.Timestamp(orders["trade_day"].min()) if state.day is None else calendar.next_trading_day(state.day)
    last = calendar.last_session()
    n = 0
    for day in calendar.trading_days(first, last) if first <= last else []:
        name = str(day.date())
        todo = orders[orders["trade_day"] == name].to_dict("records")
        symbols = {o["symbol"] for o in todo} | set(state.positions)
        quotes = {x: quote(x, day, state.marks.get(x)) for x in symbols - {CORE, LEVERED}}
        index = quote("SPY", day, state.day)
        if not np.isfinite(index.close):
            raise RuntimeError(f"SPY-Kurs vom {name} fehlt")
        for o in todo:                           # number of shares was fixed at the reference close
            if o["ref_day"]:
                x = "SPY" if o["symbol"] in (CORE, LEVERED) else o["symbol"]
                prev = index.prev if x == "SPY" else quotes[x].prev
                k = prev / _close(x, o["ref_day"])
                o["value"] *= k if np.isfinite(k) else 1.0
        limit = calendar.trading_days(day - pd.Timedelta(days=20), day)[-paper.STALE_DAYS - 1]
        stale = {x for x, q in quotes.items()
                 if not np.isfinite(q.close) and pd.Timestamp(state.marks.get(x, name)) < limit}
        nights = (day - pd.Timestamp(state.day)).days if state.day else 0
        state, row, fills = paper.settle_day(state, name, todo, quotes, index, _rate(day), nights,
                                             s.costs, s.rules, stale)
        paper.book(state, row, fills, path)
        n += 1
        log(f"  {day:%d.%m.%Y}: Konto {euro(state.equity)}  ({percent(row['ret'], digits=2)} an dem Tag, "
            f"{len(fills)} Orders, Kosten {euro(row['cost'] + row['financing'])})")
    return n


# --------------------------------------------------------------- morning ----

def _action(now: float, want: float) -> str:
    if now * want < 0:
        return "Drehen auf Kauf" if want > 0 else "Drehen auf Leerverkauf"
    if abs(want) < 1e-9:
        return "Verkaufen" if now > 0 else "Zurückkaufen"
    if abs(now) < 1e-9:
        return "Kaufen" if want > 0 else "Leerverkaufen"
    bigger = abs(want) > abs(now)
    if want > 0:
        return "Aufstocken" if bigger else "Verkleinern"
    return "Leerverkauf aufstocken" if bigger else "Leerverkauf verkleinern"


def _snapshot(x, r: ranking.Ranking, t: int, weights: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ranking of all tradable companies with reasons, and their strongest links."""
    m = x.m
    k = np.flatnonzero(x.ok[t] & np.isfinite(r.slow[t]))
    ids = np.array(m.ids)
    called = names.table()
    score = score_of(r)[t]
    points = reasons.contributions(r, t)
    fact = reasons.facts(x, t)
    b = x.graph.block(t)
    idx, w = x.graph.idx[b], x.graph.w[b]
    near = {j: [q for q in np.argsort(-w[j])[:8] if w[j, q] > 0] for j in k}
    links = pd.DataFrame([(ids[j], ids[idx[j, q]], float(w[j, q]), float(fact["day_21"].iloc[idx[j, q]]))
                          for j in k for q in near[j]], columns=["symbol", "neighbour", "weight", "day_21"])
    d = pd.DataFrame({"symbol": ids[k], "name": [called.get(s, s) for s in ids[k]],
                      "sector": np.array(m.sector_names)[m.sector[k]], "industry": np.array(m.industry_names)[m.industry[k]],
                      "score": score[k], "slow": r.slow[t, k], "fast": r.fast[t, k], "weight": weights[k],
                      "sp500": m.sp500[t, k]})
    d["rank"] = d["score"].rank(ascending=False).astype(int)
    pts = pd.DataFrame({g: v[k] for g, v in points.items()}, index=ids[k])
    f = fact.loc[ids[k]]
    friends = {ids[j]: [str(ids[idx[j, q]]) for q in near[j][:3]] for j in k}
    for side, long in (("pro", True), ("contra", False)):
        d[side] = [reasons.explain(pts.loc[s], f.loc[s], friends[s], long) for s in d["symbol"]]
    d = pd.concat([d.set_index("symbol"), pts.add_prefix("g:"), f.add_prefix("f:")], axis=1)
    return d.sort_values("rank").rename_axis("symbol").reset_index(), links


def _recent_news(x, t: int, days: int = 10) -> pd.DataFrame:
    n = x.news[(x.news["t"] > t - days) & (x.news["n_tags"] <= 10)]
    store = EncodedStore()
    pos = store.locate(n["key"].to_numpy())
    tone = np.where(pos >= 0, news_features.headline_tone(n, store, pos), np.nan)
    return (n.assign(tone=tone)[["symbol", "known_at", "title", "publisher", "source", "flags", "tone", "date_only"]]
            .sort_values("known_at", ascending=False).reset_index(drop=True))


def in_market(path=paper.DB, now=None) -> pd.Timestamp | None:
    """Trading day of orders that are being executed right now and cannot be settled yet."""
    o = paper.open_orders(path)
    day = pd.Timestamp(o["trade_day"].min()) if len(o) else None
    return day if day is not None and day < calendar.next_open(now) else None


def decide(log=print, path=paper.DB, warnings: list[str] | None = None) -> dict:
    """Rank all companies and write down the orders for the next opening auction."""
    s = settings.load()
    x = model_input.build()
    m, t = x.m, len(x.m.days) - 1
    r = ranking.rank_companies(table.make_table(x), x.y, x.ok, m.days)
    state = paper.load_state(path, s.start_capital)
    known = m.days[t - 1]                                     # last close the decision is based on
    if state.positions and pd.Timestamp(state.day) < known:
        raise RuntimeError(f"Konto ist erst bis {state.day} abgerechnet, Kurse gehen bis {known.date()}")
    trade_day = calendar.next_open()
    col = {i: j for j, i in enumerate(m.ids)}
    hold = np.zeros(len(m.ids))
    for sym, v in state.positions.items():
        if sym in col:
            hold[col[sym]] = v / state.equity
    index_hold = (state.positions.get(CORE, 0.0) / state.equity,
                  state.positions.get(LEVERED, 0.0) / state.equity * s.rules.lever)
    planner = simulator.Planner(m, score_of(r), x.ok, x.ivol, s.rules, s.weekday)
    p = planner(t, hold, index_hold)
    if p.status != "ok":
        raise RuntimeError("zu wenige handelbare Aktien, es fehlen Daten")
    ranked, links = _snapshot(x, r, t, p.weights)
    trading = bool(planner.trade[t]) or not state.positions
    info = {k: float(v) for k, v in p.info.items()}
    called = ranked.set_index("symbol")
    want = {m.ids[j]: float(p.weights[j]) * state.equity for j in np.flatnonzero(p.weights)}
    want[CORE], want[LEVERED] = p.index[0] * state.equity, p.index[1] / s.rules.lever * state.equity
    fx = _eur_usd()
    orders = []
    for sym in sorted(set(want) | set(state.positions)) if trading else []:
        now, new = state.positions.get(sym, 0.0), want.get(sym, 0.0)
        if abs(new - now) < SMALLEST and abs(new) > 0 or new == now:
            continue
        if sym in LABEL:
            price = _px("SPY") if sym == CORE else None
            why = f"bringt das Marktrisiko des Kontos auf das {info['beta']:.2f}-Fache des S&P 500".replace(".", ",")
        else:
            price = _px(sym)
            c = called.loc[sym] if sym in called.index else None
            if c is None:
                why = "wird nicht mehr gehandelt oder gehört nicht mehr zur Auswahl"
            elif new == 0:
                why = f"Rang auf {c['rank']} von {len(ranked)} gefallen" if now > 0 else \
                    f"gehört nicht mehr zu den schlechtesten (Rang {c['rank']} von {len(ranked)})"
            else:
                why = f"Rang {c['rank']} von {len(ranked)}: " + (c["pro"] if new > 0 else c["contra"])
        orders.append({"symbol": sym, "action": _action(now, new), "value": new - now, "ref_day": str(known.date()),
                       "ref_price": price, "shares": abs(new - now) * fx / price if price else None, "reason": why})
    stamp = pd.Timestamp.now(tz="Europe/Berlin")
    paper.place_orders(str(trade_day.date()), orders, stamp.isoformat(timespec="seconds"), path)

    LIVE.mkdir(parents=True, exist_ok=True)
    (LIVE / "history").mkdir(exist_ok=True)
    ranked.to_parquet(LIVE / "ranking.parquet", index=False)
    links.to_parquet(LIVE / "links.parquet", index=False)
    _recent_news(x, t).to_parquet(LIVE / "news.parquet", index=False)
    ranked[["symbol", "score", "slow", "fast", "weight"]].to_parquet(LIVE / "history" / f"{trade_day.date()}.parquet",
                                                                     index=False)
    r.weights.to_parquet(LIVE / "trust.parquet", index=False)
    now = {"decided_at": stamp.isoformat(timespec="seconds"), "trade_day": str(trade_day.date()),
           "prices_until": str(known.date()), "provisional": bool(trade_day != m.days[t] or _before_decision(trade_day)),
           "companies": int(len(ranked)), "headlines": int((x.news["t"] == t).sum()), "orders": len(orders),
           "equity": state.equity, "eur_usd": fx, "market": info, "warnings": warnings or []}
    (LIVE / "today.json").write_text(json.dumps(now, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"  {len(orders)} Orders für die Eröffnung am {trade_day:%d.%m.%Y}"
        + (" (vorläufig)" if now["provisional"] else ""))
    del x, planner, r
    gc.collect()
    machine.free_gpu()
    return now


def _before_decision(trade_day: pd.Timestamp) -> bool:
    """Is there still a night of news to come before this day's regular decision?"""
    return pd.Timestamp.now(tz=calendar.NY) < trade_day.tz_localize(calendar.NY) + pd.Timedelta(hours=8)


def _px(symbol: str) -> float | None:
    h = _history(symbol)
    return float(h["px"].iloc[-1]) if h is not None and len(h) else None


def _eur_usd() -> float:
    d = pd.read_parquet(config.MACRO_DIR / "fred_panel.parquet")
    return float(d["m_eurusd"].dropna().iloc[-1]) if "m_eurusd" in d else 1.1


# ------------------------------------------------------------------ jobs ----

def run(log=print, update: bool = True, everything: bool = False) -> dict | None:
    """Refresh, settle what is finished, decide for the next opening. Safe to run at any time.

    Returns None while today's orders are in the market: the next plan depends on their result.
    """
    held = tuple(paper.load_state().positions)
    warnings = refresh.update_all(held, everything, log) if update else []
    n = settle(log)
    if not n:
        log("  kein neuer Börsentag abzurechnen")
    busy = in_market()
    if busy is not None:
        log(f"  die Orders vom {busy:%d.%m.%Y} laufen gerade; neuer Plan nach der Abrechnung (ab 22:20 Uhr)")
        return None
    return decide(log, warnings=warnings)
