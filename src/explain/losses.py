"""Shows where an account loses money: with which part of it, in which slump, with which shares.

Used by the dashboard for the backtest and for the paper accounts alike.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.portfolio.nasdaq import BESIDE
from src.runtime import paper

INDEX, LONG, SHORT = "Index-Baustein", "Käufe", "Leerverkäufe"
TRADING, INTEREST = "Handelskosten", "Zinsen und Gebühren"


def _used(d: dict[str, pd.Series]) -> pd.DataFrame:
    """Without the parts an account never had."""
    out = pd.DataFrame(d).fillna(0.0)
    return out.loc[:, (out != 0).any()]


def played(daily: pd.DataFrame) -> pd.DataFrame:
    """Backtest: what every part of the account won or lost per day, as a fraction of its value that morning.
    Together they are the return of the day."""
    none = pd.Series(0.0, daily.index)
    return _used({INDEX: daily["core"], LONG: daily["long"], SHORT: daily["short"],
                  **{name: daily.get(name.lower(), none) for name in BESIDE.values()},
                  TRADING: -daily["cost"], INTEREST: -daily["financing"]})


def settled(path: Path) -> pd.DataFrame:
    """Paper account: the same per settled day, in euros."""
    a, o = paper.table("account", path), paper.table("orders", path)
    side = {}                                                # the account counts gold and Bitcoin among the purchases
    for symbol, name in BESIDE.items():
        worth = a["positions_json"].map(lambda p: float(json.loads(p).get(symbol, 0.0)))
        filled = o[(o["symbol"] == symbol) & (o["status"] == "ausgeführt")].groupby("trade_day")["fill_value"].sum()
        side[name] = worth - worth.shift(fill_value=0.0) - a["day"].map(filled).fillna(0.0)
    d = _used({INDEX: a["pnl_core"], LONG: a["pnl_long"] - sum(side.values()), SHORT: a["pnl_short"], **side,
               TRADING: -a["cost"], INTEREST: -a["financing"]})
    return d.set_axis(pd.to_datetime(a["day"]), axis=0)


def positions(path: Path) -> pd.DataFrame:
    """Every position of a paper account with its result after trading costs and its reasons."""
    t, o = paper.table("trades", path), paper.table("orders", path)
    t = t[~t["symbol"].isin([paper.CORE, paper.LEVERED, *BESIDE])]
    last = o.drop_duplicates(["symbol", "trade_day"], keep="last").set_index(["symbol", "trade_day"])["reason"]
    return pd.DataFrame({"symbol": t["symbol"], "long": t["side"] == "kauf", "opened": pd.to_datetime(t["opened"]),
                         "closed": pd.to_datetime(t["closed"]), "euro": t["pnl"], "move": t["pnl"] / t["invested"], "why": t["reason"],
                         "why_closed": [last.get((s, d), "") if d else "" for s, d in zip(t["symbol"], t["closed"])]})


def slumps(parts: pd.DataFrame, most: int = 6, least: float = 0.05) -> pd.DataFrame:
    """The deepest falls of an account, each from a high to the low before the next high, and what caused them.

    `parts` as from played(). The parts are fractions of the account at the high and add up to `fall`.
    A high on the day before the first one is given as NaT, as is the recovery from a fall that is not over.
    """
    ret = parts.sum(axis=1)
    after = (1 + ret).cumprod()
    top = after.cummax().clip(lower=1.0)
    number = (after >= top).cumsum()                         # grows with every new high
    out = []
    for n, run in after.groupby(number):
        low, high = run.idxmin(), run.index[0] if n else pd.NaT
        fall = run[low] / top[low] - 1
        if fall > -least:
            continue
        days = parts[(parts.index > high) & (parts.index <= low)] if n else parts[:low]
        cause = days.mul((after / (1 + ret)).reindex(days.index), axis=0).sum() / top[low]
        later = number.index[number == n + 1]
        out.append({"high": high, "low": low, "back": later[0] if len(later) else pd.NaT, "fall": fall, **cause})
    d = pd.DataFrame(out, columns=["high", "low", "back", "fall", *parts.columns])
    return d.sort_values("fall").head(most).reset_index(drop=True)


def by_period(parts: pd.DataFrame, unit: str) -> pd.DataFrame:
    """The parts per year, month or day (`unit` as in pandas), as fractions of the account at the beginning of each."""
    ret = parts.sum(axis=1)
    morning = (1 + ret).cumprod() / (1 + ret)
    label = parts.index.to_period(unit)
    return parts.mul(morning / morning.groupby(label).transform("first"), axis=0).groupby(label).sum()


def lost_and_won(flow: pd.DataFrame, unit: str = "M") -> pd.DataFrame:
    """Per part: the sum of all bad months, of all good ones, and what remains. `flow` in euros per day."""
    m = flow.groupby(flow.index.to_period(unit)).sum()
    return pd.DataFrame({"lost": m.clip(upper=0).sum(), "won": m.clip(lower=0).sum(), "rest": m.sum()}).sort_values("rest")
