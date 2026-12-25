"""The two daily jobs of the bot.

  morning   08:30 New York (usually 14:30 in Germany): fetch the news of the night,
            rank 1,500 companies, write down the orders for the opening auction
  evening   after 16:20 New York: settle the orders at the official prices, value the
            account and prepare a provisional plan in case the morning run fails

Orders are always written down before the auction they are filled in. That is what
makes the paper accounts an honest test. All strategies use the same ranking, but each
one trades its own account, and trouble in one of them never stops the others.
"""
from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from functools import lru_cache

import numpy as np
import pandas as pd

import config
from src import machine
from src.data import calendar, names, refresh
from src.explain import headlines, reasons
from src.features import model_input, panel, short_features
from src.german import euro, number, percent
from src.model import ranking, table
from src.portfolio import builder, extras, hold as longterm, nasdaq, settings, simulator, strategies
from src.portfolio.backtest import READ, listen, score_of, voice
from src.portfolio.strategies import Strategy
from src.runtime import paper, record
from src.runtime.paper import CORE, LEVERED
from src.storage import db

LIVE = config.DATA_DIR / "live"
SMALLEST = 0.50                                  # orders below 50 cents are not worth sending


def labels(s: Strategy) -> dict[str, str]:
    """What everything is called that a strategy trades besides shares."""
    index = nasdaq.etf(settings.load(s.config).rules)
    return {CORE: index, LEVERED: f"{index} mit Hebel", **nasdaq.BESIDE}


# ---------------------------------------------------------------- prices ----

def history(symbol: str) -> pd.DataFrame | None:
    """Adjusted opening and closing prices and the traded value per day. Read again only after the file has changed."""
    path = db.price_path(symbol)
    return _read(symbol, path.stat().st_mtime_ns if path.exists() else 0)


@lru_cache(maxsize=4096)
def _read(symbol: str, written: int) -> pd.DataFrame | None:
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
    h = history(symbol)
    h = h[h.index <= pd.Timestamp(day)] if h is not None else None
    return float(h["ac"].iloc[-1]) if h is not None and len(h) else float("nan")


def quote(symbol: str, day: pd.Timestamp, since: str | None) -> paper.Quote:
    """Prices of one day; `since` = day of the close at which a position was last valued."""
    h = history(symbol)
    if h is None:
        return paper.Quote(np.nan, np.nan, np.nan)
    before = h[h.index < day]
    prev = _close(symbol, since) if since else (float(before["ac"].iloc[-1]) if len(before) else np.nan)
    if day not in h.index:
        return paper.Quote(prev, np.nan, np.nan)
    return paper.Quote(prev, float(h.at[day, "ao"]), float(h.at[day, "ac"]), float(before["dvol"].iloc[-63:].mean()))


def rate(day: pd.Timestamp) -> float:
    return float(simulator.money_market(pd.DatetimeIndex([day]))[0])


# --------------------------------------------------------------- evening ----

def _still_coming(day: pd.Timestamp) -> bool:
    """Some prices reach Yahoo late. The first evening run waits for them, the second one at 18:00 New York does not."""
    return pd.Timestamp.now(tz=calendar.NY) < (day + pd.Timedelta(hours=17, minutes=45)).tz_localize(calendar.NY)


def settle(s: Strategy, log=print) -> int:
    """Book every finished trading day since the last booking. Returns the number of days."""
    _read.cache_clear()
    c = settings.load(s.config)
    state = paper.load_state(s.account, c.start_capital)
    orders = paper.open_orders(s.account)
    if state.day is None and orders.empty:
        return 0
    first = pd.Timestamp(orders["trade_day"].min()) if state.day is None else calendar.next_trading_day(state.day)
    last, fees = calendar.last_session(), (last_plan(s) or {}).get("borrow")
    n = 0
    for day in calendar.trading_days(first, last) if first <= last else []:
        name = str(day.date())
        todo = orders[orders["trade_day"] == name].to_dict("records")
        symbols = {o["symbol"] for o in todo} | set(state.positions)
        quotes = {x: quote(x, day, state.marks.get(x)) for x in symbols - {CORE, LEVERED}}
        index, bench = quote(c.rules.index, day, state.day), quote("SPY", day, state.day)
        if not np.isfinite(index.close + bench.close):
            raise RuntimeError(f"{'SPY' if np.isfinite(index.close) else c.rules.index}-Kurs vom {name} fehlt")
        late = [o["symbol"] for o in todo if o["symbol"] in quotes and not np.isfinite(quotes[o["symbol"]].open)]
        if late and _still_coming(day):          # without a price an order would lapse
            log(f"  {s.name}: Kurse vom {day:%d.%m.%Y} fehlen noch für {', '.join(late)}, zweiter Versuch um Mitternacht")
            break
        for o in todo:                           # number of shares was fixed at the reference close
            if o["ref_day"]:
                x = c.rules.index if o["symbol"] in (CORE, LEVERED) else o["symbol"]
                prev = index.prev if x == c.rules.index else quotes[x].prev
                k = prev / _close(x, o["ref_day"])
                o["value"] *= k if np.isfinite(k) else 1.0
        limit = calendar.trading_days(day - pd.Timedelta(days=20), day)[-paper.STALE_DAYS - 1]
        stale = {x for x, q in quotes.items()
                 if not np.isfinite(q.close) and pd.Timestamp(state.marks.get(x, name)) < limit}
        nights = (day - pd.Timestamp(state.day)).days if state.day else 0
        state, row, fills = paper.settle_day(state, name, todo, quotes, index, rate(day), nights,
                                             c.costs, c.rules, stale, bench, fees)
        paper.book(state, row, fills, s.account)
        n += 1
        log(f"  {s.name} am {day:%d.%m.%Y}: Konto {euro(state.equity)}  ({percent(row['ret'], digits=2)} an dem Tag, "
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


def _snapshot(x, r: ranking.Ranking, t: int, told: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ranking of all tradable companies with reasons, and their strongest links. `told`: see record.latest()."""
    m = x.m
    k = np.flatnonzero(x.ok[t] & np.isfinite(r.slow[t]))
    ids = np.array(m.ids)
    called = names.table()
    score = score_of(r)[t]
    points = reasons.contributions(r, t)
    fact = reasons.facts(x, t)
    if told is not None:
        fact = fact.join(told)
    b = x.graph.block(t)
    idx, w = x.graph.idx[b], x.graph.w[b]
    near = {j: [q for q in np.argsort(-w[j])[:8] if w[j, q] > 0] for j in k}
    links = pd.DataFrame([(ids[j], ids[idx[j, q]], float(w[j, q]), float(fact["day_21"].iloc[idx[j, q]]))
                          for j in k for q in near[j]], columns=["symbol", "neighbour", "weight", "day_21"])
    d = pd.DataFrame({"symbol": ids[k], "name": [called.get(s, s) for s in ids[k]],
                      "sector": np.array(m.sector_names)[m.sector[k]], "industry": np.array(m.industry_names)[m.industry[k]],
                      "score": score[k], "slow": r.slow[t, k], "fast": r.fast[t, k], "sp500": m.sp500[t, k]})
    d["rank"] = d["score"].rank(ascending=False).astype(int)
    vol = simulator.market_volatility(m.bench)[t] * np.sqrt(252)
    gain, risk = builder.outlook(score[k], x.ivol[t, k], vol)
    d["gain"], d["swing"] = gain, np.sqrt(risk)              # expected gain and usual swing over the next HORIZON days
    pts = pd.DataFrame({g: v[k] for g, v in points.items()}, index=ids[k])
    f = fact.loc[ids[k]]
    friends = {ids[j]: [str(ids[idx[j, q]]) for q in near[j][:3]] for j in k}
    for side, long in (("pro", True), ("contra", False)):
        d[side] = [reasons.explain(pts.loc[s], f.loc[s], friends[s], long) for s in d["symbol"]]
    d = pd.concat([d.set_index("symbol"), pts.add_prefix("g:"), f.add_prefix("f:")], axis=1)
    return d.sort_values("rank").rename_axis("symbol").reset_index(), links


def _recent_news(x, t: int) -> pd.DataFrame:
    n = x.news[(x.news["t"] > t - headlines.DAYS) & (x.news["n_tags"] <= headlines.MAX_TAGS)]
    return (n.assign(tone=headlines.tones(n), ago=t - n["t"])[["symbol", "known_at", "title", "publisher", "source", "flags", "tone", "date_only", "n_tags", "ago"]]
            .sort_values("known_at", ascending=False).reset_index(drop=True))


def _bridge_gaps(x, t: int, log) -> None:
    """A held share whose last closing price is missing is judged by the days before. Otherwise the bot
    would sell it only because a price came late. After STALE_DAYS without a price it does leave the selection."""
    col = {i: j for j, i in enumerate(x.m.ids)}
    for sym in held():
        j = col.get(sym)
        if j is not None and not x.ok[t, j] and not np.isfinite(x.m.ac[t - 1, j]) and x.ok[t - paper.STALE_DAYS:t, j].any():
            x.ok[t, j] = True
            log(f"  {sym}: letzter Kurs fehlt, es zählt der davor")


def in_market(s: Strategy, now=None) -> pd.Timestamp | None:
    """Trading day of orders that are being executed right now and cannot be settled yet."""
    o = paper.open_orders(s.account)
    day = pd.Timestamp(o["trade_day"].min()) if len(o) else None
    return day if day is not None and day < calendar.next_open(now) else None


def _each(which: Sequence[Strategy], job: Callable, log) -> tuple[list, list[Exception]]:
    """Do something for every strategy: (results, errors). An error in one of them must not stop the others."""
    done, failed = [], []
    for s in which:
        try:
            done.append(job(s))
        except Exception as e:  # noqa: BLE001
            log(f"  ! {s.name}: {type(e).__name__}: {e}")
            failed.append(e)
    return done, failed


def _why(rules: longterm.Rules, x, score: np.ndarray, t: int, ranked: pd.DataFrame, vol: float, bad: np.ndarray | None,
         recent: pd.DataFrame) -> Callable:
    """The reason for an order in one share: function of the symbol, the part of the account now and the wanted one.
    `bad`: bad news per company, only for shares held for the long run. `recent`: the headlines of the last days."""
    c = ranked.set_index("symbol")
    col = {i: j for j, i in enumerate(x.m.ids)}
    liquid = x.ok[t] & (x.m.adv[t] >= rules.min_adv)
    gain, risk = builder.outlook(score[t], x.ivol[t], vol)
    where = longterm.place(score[t], x.ok[t], liquid & np.isfinite(x.ivol[t]) & np.isfinite(score[t]))

    def why(sym: str, now: float, want: float) -> str:
        if sym not in c.index:
            return "wird nicht mehr gehandelt oder gehört nicht mehr zur Auswahl"
        r, j = c.loc[sym], col[sym]
        place = f"Rang {r['rank']} von {len(ranked)}"
        if want and now > 0 and bad is not None:
            return f"{longterm.why_resized(now, want, rules)} ({place})"
        if want:
            text = f"{place}: {r['pro'] if want > 0 else r['contra']}"
            return f"{reasons.bet(want, gain[j], risk[j])}. {text}" if rules.bet and want > 0 else text
        if now < 0:
            return f"{reasons.too_crowded(r['f:sold_short'])} ({place})" if r["f:sold_short"] > rules.crowded else \
                f"gehört nicht mehr zu den schlechtesten ({place})"
        if bad is not None and longterm.because_of_news(where[j], bad[j], rules):
            title = headlines.behind(recent[recent["symbol"] == sym], int(bad[j]), sym, r["name"])
            fact = r[[k for k in r.index if k.startswith("f:")]].rename(lambda k: k[2:])
            return f"{reasons.bad_news(int(bad[j]), fact, title)}. {place}, nicht gut genug, um trotzdem zu bleiben"
        if rules.bet and liquid[j] and (score[t, liquid] > score[t, j]).sum() < rules.names * rules.leave:
            return f"{reasons.bet_ended(rules.bet * gain[j] / risk[j])} ({place})"
        return f"Rang auf {r['rank']} von {len(ranked)} gefallen"

    return why


def order_list(state: paper.State, want: dict[str, float], known: pd.Timestamp, fx: float, reason: Callable, index: str = "SPY") -> list[dict]:
    """The orders that turn an account into the wanted one (values at the close of `known`, short < 0). `index`: ETF of its index part."""
    out = []
    for sym in sorted(set(want) | set(state.positions)):
        now, new = state.positions.get(sym, 0.0), want.get(sym, 0.0)
        if abs(new - now) < SMALLEST and abs(new) > 0 or new == now:
            continue
        price = _px(index) if sym == CORE else None if sym == LEVERED else _px(sym)
        out.append({"symbol": sym, "action": _action(now, new), "value": new - now, "ref_day": str(known.date()), "ref_price": price,
                    "shares": abs(new - now) * fx / price if price else None, "reason": reason(sym, now, new)})
    return out


def _last_sold(s: Strategy, days: pd.DatetimeIndex, col: dict[str, int]) -> np.ndarray:
    """Row of the day on which each share was last sold, far in the past if never. See simulator.Planner."""
    out = np.full(len(col), -10 ** 6)
    done = paper.table("trades", s.account).dropna(subset=["closed"]).sort_values("closed")
    for sym, day in zip(done["symbol"], done["closed"]):
        if sym in col:
            out[col[sym]] = days.searchsorted(pd.Timestamp(day))
    return out


def _orders(s: Strategy, x, r: ranking.Ranking, t: int, ranked: pd.DataFrame, recent: pd.DataFrame, trade_day: pd.Timestamp, log) -> dict:
    """Plan of one strategy: writes down its orders and returns what the dashboard shows about it."""
    c, score = settings.load(s.config), score_of(r)
    m = nasdaq.follow(x.m, c.rules.index)
    state = paper.load_state(s.account, c.start_capital)
    known = m.days[t - 1]                                     # last close the decision is based on
    if not np.isfinite(m.bench["ac"].iloc[t - 1]):
        raise RuntimeError(f"{c.rules.index}-Kurs vom {known.date()} fehlt")
    if state.positions and pd.Timestamp(state.day) < known:
        raise RuntimeError(f"Konto ist erst bis {state.day} abgerechnet, Kurse gehen bis {known.date()}")
    col = {i: j for j, i in enumerate(m.ids)}
    hold = np.zeros(len(m.ids))
    for sym, v in state.positions.items():
        if sym in col:
            hold[col[sym]] = v / state.equity
    index_hold = (state.positions.get(CORE, 0.0) / state.equity,
                  state.positions.get(LEVERED, 0.0) / state.equity * c.rules.lever)
    legs = nasdaq.leg_prices(c.rules, m.days)
    shorted = short_features.sold_short(x.feats) if c.rules.borrow else None
    bad = longterm.bad_news(headlines.events(x.news, m.ids, t + 1), x.feats, x.ok, r.parts["Nachrichten"], t) if c.rules.own else None
    planner = simulator.Planner(m, score, x.ok, x.ivol, c.rules, c.weekday, legs, bad, shorted)
    if bad is not None:
        planner.sold = _last_sold(s, m.days, col)
    p = planner(t, hold, index_hold)
    if p.status != "ok":
        raise RuntimeError("zu wenige handelbare Aktien, es fehlen Daten")
    info = {k: float(v) for k, v in p.info.items()}
    want = {m.ids[j]: float(p.weights[j]) * state.equity for j in np.flatnonzero(p.weights)}
    want[CORE], want[LEVERED] = p.index[0] * state.equity, p.index[1] / c.rules.lever * state.equity
    for e in planner.extras:
        info[e.key] = planner.resized(t, e, state.positions.get(e.symbol, 0.0) / state.equity)
        want[e.symbol] = info[e.key] * state.equity
    fees = {} if shorted is None else {sym: round(float(nasdaq.borrow_fee(shorted[t, col[sym]], c.rules)), 4)
                                       for sym, v in (state.positions | want).items() if v < 0 and sym in col}
    side = {e.symbol: e for e in planner.extras}
    why, fx = _why(c.rules, x, score, t, ranked, info["index_vol"], None if bad is None else bad[t], recent), eur_usd()

    def reason(sym: str, now: float, new: float) -> str:
        if sym in side:
            return extras.why(legs[sym]["ac"], now / state.equity, new / state.equity, side[sym])
        if sym in (CORE, LEVERED):
            return f"bringt das Marktrisiko des Kontos auf das {number(info['beta'], 2)}-Fache des {nasdaq.INDEXES[c.rules.index]}"
        text = why(sym, now / state.equity, new / state.equity)
        return f"{text}. Leihgebühr etwa {percent(fees[sym], False, 0)} im Jahr" if new < 0 and fees.get(sym, 0.0) >= 0.01 else text

    trading = bool(planner.trade[t]) or not state.positions
    orders = order_list(state, want, known, fx, reason, c.rules.index) if trading else []
    stamp = pd.Timestamp.now(tz="Europe/Berlin").isoformat(timespec="seconds")
    paper.place_orders(str(trade_day.date()), orders, stamp, s.account)
    provisional = bool(trade_day != m.days[t] or _before_decision(trade_day))
    log(f"  {s.name}: {len(orders)} Orders für die Eröffnung am {trade_day:%d.%m.%Y}" + (" (vorläufig)" if provisional else ""))
    return {"decided_at": stamp, "trade_day": str(trade_day.date()), "prices_until": str(known.date()), "provisional": provisional,
            "companies": int(len(ranked)), "headlines": int((x.news["t"] == t).sum()), "orders": len(orders),
            "equity": state.equity, "eur_usd": fx, "market": info, "borrow": fees}


def decide(which: Sequence[Strategy], log=print, warnings: list[str] | None = None) -> tuple[list[tuple[Strategy, dict]], list[Exception]]:
    """Rank all companies, then write down the orders of every strategy in `which` for the next opening auction."""
    x = model_input.build(read=READ)
    t = len(x.m.days) - 1
    _bridge_gaps(x, t, log)
    r = ranking.rank_companies(table.make_table(x), x.y, x.ok, x.m.days)
    voices, plain = {s: voice(settings.load(s.config).rules) for s in strategies.ALL}, (0.0, 0.0)
    heard, tables = {plain: r}, {plain: _snapshot(x, r, t)}

    def hear(s: Strategy) -> None:
        v = voices[s]
        if v not in heard:
            q = listen(r, x, *v)
            tables[v] = _snapshot(x, q, t, record.latest(record.forecasts(), x, t) if q.extra is not None else None)
            heard[v] = q

    deaf = _each(strategies.ALL, hear, log)[1]
    recent = _recent_news(x, t)
    trade_day = calendar.next_open()
    LIVE.mkdir(parents=True, exist_ok=True)
    (LIVE / "history").mkdir(exist_ok=True)

    def job(s: Strategy) -> tuple[Strategy, dict]:
        plan = _orders(s, x, heard[voices[s]], t, tables[voices[s]][0], recent, trade_day, log) | {"warnings": warnings or []}
        db.save_text(json.dumps(plan, ensure_ascii=False, indent=1), LIVE / s.plan)
        return s, plan

    plans, failed = _each([s for s in which if voices[s] in heard], job, log)
    parts = {s.share: paper.planned(s.account, settings.load(s.config).start_capital) for s in strategies.accounts()}
    files = {s.ranking: voices[s] for s in reversed(strategies.ALL) if voices[s] in heard}
    for name, v in files.items():
        db.save(tables[v][0].assign(**{k: tables[v][0]["symbol"].map(p).fillna(0.0) for k, p in parts.items()}), LIVE / name)
    db.save(tables[plain][1], LIVE / "links.parquet")
    db.save(recent, LIVE / "news.parquet")
    past = tables[plain][0][["symbol", "score", "slow", "fast"]]
    past = past.assign(**{k: past["symbol"].map(p).fillna(0.0) for k, p in parts.items()},
                       **{f"score_{s.results}": past["symbol"].map(tables[voices[s]][0].set_index("symbol")["score"])
                          for s in strategies.ALL if voices[s] != plain and voices[s] in heard})
    db.save(past, LIVE / "history" / f"{trade_day.date()}.parquet")
    db.save(r.weights, LIVE / "trust.parquet")
    del x, r, heard
    machine.free_memory()
    return plans, deaf + failed


def last_plan(s: Strategy) -> dict | None:
    """The latest decision of a strategy."""
    f = LIVE / s.plan
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def active() -> list[Strategy]:
    """The strategies of the bot, and every guest that has decided at least once."""
    return [s for s in strategies.accounts() if s in strategies.ALL or last_plan(s)]


def _before_decision(trade_day: pd.Timestamp) -> bool:
    """Is there still a night of news to come before this day's regular decision?"""
    return pd.Timestamp.now(tz=calendar.NY) < trade_day.tz_localize(calendar.NY) + pd.Timedelta(hours=8)


def _px(symbol: str) -> float | None:
    h = history(symbol)
    return float(h["px"].iloc[-1]) if h is not None and len(h) else None


def eur_usd() -> float:
    d = pd.read_parquet(config.MACRO_DIR / "fred_panel.parquet")
    return float(d["m_eurusd"].dropna().iloc[-1]) if "m_eurusd" in d else 1.1


# ------------------------------------------------------------------ jobs ----

def held() -> tuple[str, ...]:
    """Shares in any of the accounts, or ordered for one."""
    return tuple(sorted({x for s in strategies.accounts() for x in paper.symbols(s.account)}))


def run(log=print, update: bool = True, everything: bool = False, before: Callable[[], list[str]] | None = None) -> list[tuple[Strategy, dict]]:
    """Refresh, settle what is finished, decide for the next opening. Safe to run at any time.

    Returns the new plans. A strategy whose orders are in the market gets none, because its next plan
    depends on their result. Guests are only settled: what they buy is up to them.
    `before`: what has to be done with the new data before the decision. It returns warnings.
    """
    warnings = refresh.update_all(held(), everything, log) if update else []

    def finish(s: Strategy) -> Strategy | None:
        days, busy = settle(s, log), in_market(s)
        if busy is not None:
            log(f"  {s.name}: Die Orders vom {busy:%d.%m.%Y} sind noch nicht abgerechnet, neuer Plan danach")
        elif not days:
            log(f"  {s.name}: kein neuer Börsentag abzurechnen")
        return s if busy is None else None

    free, failed = _each(strategies.ALL, finish, log)
    failed += _each(strategies.GUESTS, lambda s: settle(s, log), log)[1]
    free, plans = [s for s in free if s], []
    if free:
        if before is not None:
            machine.free_memory()                             # the language model needs the graphics card
            warnings += before()
        plans, more = decide(free, log, warnings)
        failed += more
    if failed:                                                # reported only now, so that everything else is done
        raise failed[0]
    return plans
