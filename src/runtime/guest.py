"""A guest trades along for comparison: the language model Claude Sonnet.

It reads the bot's ranking, the headlines and its own account, and then decides freely within a few limits.
Its orders are written down before the opening auction and booked by the evening run, exactly like those of
the bot. The bot never decides for it, and nothing it does changes the bot. Used through scripts/sonnet.py.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.data import calendar, news_live
from src.german import euro, number, percent
from src.portfolio import settings, simulator, strategies
from src.runtime import daily, paper
from src.storage import db

ETF = {"ETF1": paper.CORE, "ETF3": paper.LEVERED}             # what the guest calls the two index funds
NAME = {v: k for k, v in ETF.items()}
MAX_LONG, MAX_SHORT, MAX_TOTAL = 1.6, 1.0, 3.0                # parts of the account; in the total ETF3 counts three times
HEAD = "Kürzel | Firma | Branche | Rang | Kurs $ | 1 Tag | 5 Tage | 21 Tage | 1 Jahr | erwartet 40 T | Schwankung 40 T | Gründe"


def _part(v: float) -> str:
    return percent(v, False, 0)


RULES = (f"Käufe zusammen höchstens {_part(MAX_LONG)}, Leerverkäufe höchstens {_part(MAX_SHORT)}, alles zusammen höchstens "
         f"{_part(MAX_TOTAL)} des Kontos (ETF3 zählt dreifach). ETF1 ist ein S&P-500-ETF, ETF3 einer mit dreifachem Hebel.")


def _state() -> paper.State:
    s = strategies.SONNET
    return paper.load_state(s.account, settings.load(s.config).start_capital)


def _ranking() -> pd.DataFrame:
    return pd.read_parquet(daily.LIVE / "ranking.parquet").set_index("symbol")


def _headlines(symbols, most: int) -> dict[str, list[str]]:
    """Latest headlines per share, typical events (upgrade, estimates beaten ...) first."""
    n = pd.read_parquet(daily.LIVE / "news.parquet")
    n = n[n["symbol"].isin(list(symbols))].drop_duplicates(["symbol", "title"]).assign(event=lambda d: d["flags"] != 0)
    out = {}
    for s, g in n.groupby("symbol"):
        g = g.sort_values(["event", "known_at"], ascending=False).head(most).sort_values("known_at", ascending=False)
        out[s] = [f"{at:%d.%m.} {title[:130]}" for at, title in zip(g["known_at"], g["title"])]
    return out


def _line(s: str, c: pd.Series, why: str) -> str:
    move = " | ".join(percent(c[f"f:{k}"], digits=0 if k == "year" else 1) if np.isfinite(c[f"f:{k}"]) else "–"
                      for k in ("day_1", "day_5", "day_21", "year"))
    return (f"{s} | {c['name'][:26]} | {c['sector'][:14]} | {int(c['rank'])} | {number(c['f:price'], 2)} | {move} | "
            f"{percent(c['gain'])} | ±{c['swing'] * 100:.0f} % | {why}")


def picture() -> str:
    """What the guest sees before it decides."""
    r, state = _ranking(), _state()
    made = pd.Timestamp((daily.LIVE / "ranking.parquet").stat().st_mtime, unit="s", tz="Europe/Berlin")
    c = daily.history("SPY")["ac"]
    back = lambda n: percent(c.iloc[-1] / c.iloc[-1 - n] - 1)
    vol = simulator.market_volatility(pd.DataFrame({"ac": [*c, np.nan]}))[-1] * np.sqrt(252)
    held = [x for x in state.positions if x not in NAME]
    out = [f"# Entscheidung für die Eröffnung am {calendar.next_open():%d.%m.%Y}",
           f"Kurse bis {c.index[-1]:%d.%m.%Y}, Rangliste und Nachrichten vom {made:%d.%m.%Y, %H:%M} Uhr. {RULES}",
           f"S&P 500: 1 Tag {back(1)}, 5 Tage {back(5)}, 21 Tage {back(21)}, 1 Jahr {back(252)}, "
           f"{percent(c.iloc[-1] / c.iloc[-200:].mean() - 1)} gegenüber dem 200-Tage-Durchschnitt; "
           f"erwartete Schwankung {_part(vol)} im Jahr; Geldmarktzins {percent(daily.rate(c.index[-1]), False)}",
           "", f"Dein Konto: {euro(state.equity)}, Bargeld {euro(state.equity - sum(state.positions.values()))}"]
    trades = paper.table("trades", strategies.SONNET.account)
    gain = trades[trades["closed"].isna()].drop_duplicates("symbol", keep="last").set_index("symbol")["pnl"]
    for x, v in sorted(state.positions.items(), key=lambda kv: -abs(kv[1])):
        place = "" if x in NAME else f", Rang {r.at[x, 'rank']}" if x in r.index else ", nicht mehr in der Liste"
        out.append(f"- {NAME.get(x, x)}: {euro(v)} ({_part(v / state.equity)}), Ergebnis bisher {euro(gain.get(x, 0.0), True)}{place}")
    best, worst = r.head(20), r.tail(12).iloc[::-1]
    rest = r.sort_values("f:adv", ascending=False)
    rest = rest[~rest.index.isin([*best.index, *worst.index])].head(20)
    out += ["", "## Die 20 besten in der Rangliste des Bots", HEAD, *(_line(s, z, z["pro"]) for s, z in best.iterrows()),
            "", "## Die 12 schlechtesten", HEAD, *(_line(s, z, z["contra"]) for s, z in worst.iterrows()),
            "", "## Die 20 meistgehandelten übrigen Firmen", HEAD,
            *(_line(s, z, (z["pro"] if z["score"] > 0 else f"dagegen: {z['contra']}")[:110]) for s, z in rest.iterrows())]
    show = list(dict.fromkeys([*held, *best.index, *rest.index[:12]]))
    news = _headlines(show, 2)
    out += ["", "## Schlagzeilen zu deinen Aktien, zu den Besten und zu den Großen", *(f"{s}: " + " / ".join(news[s]) for s in show if s in news)]
    market, _ = news_live.fetch_yahoo(["SPY", "QQQ", "DIA"])
    market = market.sort_values("known_at", ascending=False).drop_duplicates("title").head(14)
    return "\n".join([*out, "", "## Schlagzeilen zum Gesamtmarkt", *(f"{at:%d.%m.} {t[:140]}" for at, t in zip(market["known_at"], market["title"]))])


def details(symbols: list[str]) -> str:
    """More about single companies."""
    r, news, out = _ranking(), _headlines(symbols, 6), [HEAD]
    for s in symbols:
        if s not in r.index:
            out.append(f"{s}: nicht in der Liste der handelbaren Firmen")
            continue
        c = r.loc[s]
        points = "; ".join(f"{k[2:]} {number(c[k], 2, True)}" for k in r.columns if k.startswith("g:"))
        out += [_line(s, c, f"dafür: {c['pro']} / dagegen: {c['contra']}"),
                f"   Punkte: {points}. Beta {number(c['f:beta'], 2)}, letzte Zahlen vor {c['f:earn_age']:.0f} Tagen",
                *(f"   {x}" for x in news.get(s, ["keine Schlagzeilen"]))]
    return "\n".join(out)


def check(target: dict[str, float], tradable) -> None:
    """Refuse what the rules do not allow. `target`: part of the account per share, short < 0."""
    unknown = [s for s in target if s not in ETF and s not in tradable]
    if unknown:
        raise ValueError(f"unbekannt oder nicht handelbar: {', '.join(unknown)}")
    if any(v < 0 for s, v in target.items() if s in ETF):
        raise ValueError("ETFs können nur gekauft werden")
    long, short = sum(v for v in target.values() if v > 0), -sum(v for v in target.values() if v < 0)
    total = sum(abs(v) * (3 if s == "ETF3" else 1) for s, v in target.items())
    if long > MAX_LONG + 1e-9 or short > MAX_SHORT + 1e-9 or total > MAX_TOTAL + 1e-9:
        raise ValueError(f"zu viel Einsatz: Käufe {_part(long)}, Leerverkäufe {_part(short)}, alles zusammen {_part(total)}. {RULES}")


def decide(target: dict[str, float], why: str, reasons: dict[str, str] | None = None) -> dict:
    """Write down the guest's orders for the next opening auction. Shares that are not in `target` are sold."""
    s, state, r = strategies.SONNET, _state(), _ranking()
    reasons = {x.upper(): text for x, text in (reasons or {}).items()}
    target = {x.upper(): float(v) for x, v in target.items() if v}
    check(target, {*r.index, *state.positions})
    known, day = daily.history("SPY").index[-1], calendar.next_open()
    if state.positions and pd.Timestamp(state.day) < known:
        raise RuntimeError(f"Konto ist erst bis {state.day} abgerechnet, Kurse gehen bis {known.date()}")
    want = {ETF.get(x, x): v * state.equity for x, v in target.items()}
    fx = daily.eur_usd()
    orders = daily.order_list(state, want, known, fx, lambda x, now, new: reasons.get(NAME.get(x, x), why))
    stamp = pd.Timestamp.now(tz="Europe/Berlin").isoformat(timespec="seconds")
    paper.place_orders(str(day.date()), orders, stamp, s.account)
    plan = {"decided_at": stamp, "trade_day": str(day.date()), "prices_until": str(known.date()), "provisional": False,
            "orders": len(orders), "equity": state.equity, "eur_usd": fx, "target": target, "why": why, "market": {}, "warnings": []}
    db.save_text(json.dumps(plan, ensure_ascii=False, indent=1), daily.LIVE / s.plan)
    return plan
