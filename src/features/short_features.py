"""How many investors bet against a company, from the reports about short sales (src/data/short_interest.py).

  short_part     shares sold short, as a part of all shares of the company
  short_days     days of usual trading it would take to buy them back
  short_change   change since the report before, as a part of all shares
"""
from __future__ import annotations

from collections.abc import Mapping, MutableMapping

import numpy as np
import pandas as pd

from src.data import short_interest, universe
from src.features.panel import Market

NAMES = ("short_part", "short_days", "short_change")
VALID = 30                                       # a report counts for this many trading days, then it is too old


def owners(d: pd.DataFrame, ids: list[str]) -> pd.DataFrame:
    """The reports with a column `j`: the company that had this ticker on that day. FINRA writes BRK-B as BRKB."""
    changed = {*universe.ticker_table(), *universe.RENAMED, *universe.REUSED}
    ticker = {t.replace("-", ""): t for t in sorted({*ids, *changed})}
    d = d[d["symbol"].isin(ticker)]
    who = universe.series_ids(d["symbol"].map(ticker), d["day"], set(ids)).map({s: j for j, s in enumerate(ids)})
    d = d.assign(j=who).dropna(subset=["j"]).astype({"j": int})
    return d.sort_values("short").drop_duplicates(["day", "j"], keep="last")


def sold_short(feats: Mapping[str, np.ndarray]) -> np.ndarray:
    """The part of each share that is sold short, also for a company that is not tradable for some days (Compact leaves it out then)."""
    return pd.DataFrame(feats["short_part"]).ffill(limit=VALID).to_numpy(np.float32)


def short_features(m: Market, shares: np.ndarray, out: MutableMapping, table: pd.DataFrame | None = None) -> None:
    """`shares`: number of shares of each company per day, on the price basis of that day."""
    found = {k: np.full(m.shape, np.nan, np.float32) for k in NAMES}
    for day, x in owners(short_interest.load() if table is None else table, m.ids).groupby("day"):
        s = int(m.days.searchsorted(day))                    # the settlement day, which is a trading day
        t = s + short_interest.DELAY
        if t >= len(m.days) or m.days[s] != day:
            continue
        j = x["j"].to_numpy()
        now, before, volume = (x[c].to_numpy(float) for c in ("short", "before", "volume"))
        n = np.where(shares[s, j] >= 1e5, shares[s, j], np.nan)
        part, change = now / n, (now - before) / n
        found["short_part"][t, j] = np.where(part <= 1.5, part, np.nan)          # more than that: wrong number of shares
        found["short_days"][t, j] = np.where(volume > 1000, now / np.maximum(volume, 1), np.nan)
        found["short_change"][t, j] = np.where(np.abs(change) < 0.5, change, np.nan)
    for k, v in found.items():
        out[k] = pd.DataFrame(v).ffill(limit=VALID).to_numpy(np.float32)
