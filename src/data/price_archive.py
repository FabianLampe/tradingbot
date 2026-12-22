"""Repairs for price files from open archives, and a check for survivorship.

Yahoo drops companies that leave the exchange. A backtest that only knows today's
listings therefore tests on survivors, which flatters every result. The archives
close most of this gap (see us_universe); `coverage_by_year` shows what is left.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config
from src.data import universe

FNSPID_JOINTS = pd.to_datetime(["2015-01-02", "2020-07-06"])
_COLS = ["open", "high", "low", "close", "adj_close", "volume"]


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Usable rows only; a missing opening, high or low becomes the close."""
    df = df[_COLS].apply(pd.to_numeric, errors="coerce")
    df = df[(df["close"] > 0) & (df["adj_close"] > 0)]
    for c in ("open", "high", "low"):
        df[c] = df[c].where(df[c] > 0, df["close"])
    df["high"] = df[["open", "high", "low", "close"]].max(axis=1)
    df["low"] = df[["open", "high", "low", "close"]].min(axis=1)
    df.index.name = "date"
    return df[~df.index.duplicated(keep="last")].sort_index()


def _backwards(step: pd.Series) -> pd.Series:
    """Factor that moves every row onto the basis of the last one."""
    return step[::-1].cumprod()[::-1].shift(-1).fillna(1.0)


def one_basis(df: pd.DataFrame) -> pd.DataFrame:
    """Repair the joints where the pieces of an FNSPID file meet.

    The archive was put together from downloads of different years. Each piece only
    knows the splits and dividends up to its own download day:

      split      the price jumps (Vapotherm: x 8 on 2020-07-06). The true move of that
                 one day is lost; it counts as zero.
      dividends  adj_close jumps (Pioneer: -20 % on 2020-07-06, the share gained 2 %).
                 A real dividend can only raise adj_close/close: every fall is a joint.
    """
    r = (df["close"] / df["close"].shift(1)).fillna(1.0)
    f = _backwards(r.where((np.abs(np.log(r)) > np.log(1.3)) & df.index.isin(FNSPID_JOINTS), 1.0))
    df = df.assign(volume=df["volume"] / f, **{c: df[c] * f for c in ("open", "high", "low", "close", "adj_close")})
    q = df["adj_close"] / df["close"]
    step = (q / q.shift(1)).fillna(1.0)
    joint = (step < 0.999) | ((step > 1.001) & df.index.isin(FNSPID_JOINTS))
    return df.assign(adj_close=df["adj_close"] * _backwards(step.where(joint, 1.0)))


def coverage_by_year(ids: list[str] | None = None) -> pd.DataFrame:
    """Share of index members with usable prices, per year (survivorship check)."""
    ids = ids or [p.stem for p in config.PRICES_DIR.glob("*.parquet")]
    span = {}
    for s in ids:
        idx = pd.read_parquet(config.PRICES_DIR / f"{s}.parquet", columns=["close"]).index
        if len(idx):
            span[s] = idx
    days = pd.DatetimeIndex([f"{y}-06-28" for y in range(2012, pd.Timestamp.today().year + 1)])
    mask = universe.membership_mask(days, sorted(span))
    hist = universe.load_pit_history()
    out = []
    for d in days:
        members = hist[hist["date"] <= d]["members"].iloc[-1]
        ok = sum(1 for s in mask.columns[mask.loc[d].values]
                 if np.any((span[s] >= d - pd.Timedelta(days=6)) & (span[s] <= d + pd.Timedelta(days=6))))
        out.append({"year": d.year, "members": len(members), "with_prices": ok,
                    "share": round(ok / len(members), 3)})
    return pd.DataFrame(out)
