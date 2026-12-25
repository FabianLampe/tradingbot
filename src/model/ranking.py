"""Turns features into expected returns: prior knowledge that has to prove itself.

Every signal starts with the sign and weight that finance research gave it before
our test period (prior.py). At the start of each quarter its track record so far
decides how much it still counts:

    multiplier = 1 + t/2, limited to 0 ... 2

where t is the t-statistic of its past forecasts. A signal that keeps working
counts up to double, one that fails is switched off, and one without evidence
keeps its prior weight. Fitting all weights freely to the data was tested too and
was clearly worse: with a signal this weak it mostly learns noise.

Signals come in two speeds. Trend, earnings, quality or calmness still work after
three months; reversals and news about linked companies are over within two weeks.
Slow signals decide what to hold, fast ones mainly when to buy or sell.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from src.model.prior import PRIOR
from src.model.table import Table, newey_west_t, rank_gpu

FAST = {"Nachbarn", "Umkehr", "Saison & Umsatz"}
JUDGE = {"slow": 20, "fast": 5}      # forecast horizon (days) on which a signal is judged
SLOW_RATE = 0.0035                   # expected return per day, per sigma of score and unit of volatility
FAST_REACH = 0.018                   # the same for the fast score, summed over its whole life
CLIP = 3.0
FIRST = "2013-01-02"
SELLERS = "Leerverkäufer"            # a voice that only some strategies listen to, see with_short_sellers()
ANALYST = "Eigener Analyst"          # another one, see with_analyst()


def speed(group: str) -> str:
    return "fast" if group in FAST else "slow"


@dataclass
class Ranking:
    slow: np.ndarray                 # score [day, company], mean 0 and std 1 per day
    fast: np.ndarray
    parts: dict[str, np.ndarray]     # contribution of each group to its score
    weights: pd.DataFrame            # what the model believes: one row per quarter and signal
    extra: np.ndarray | None = None  # expected return per unit of volatility that comes on top, see with_analyst()

    def alpha(self, ivol: np.ndarray, horizon: int) -> np.ndarray:
        """Expected company-specific return over `horizon` days."""
        z = SLOW_RATE * horizon * np.clip(self.slow, -CLIP, CLIP) + FAST_REACH * np.clip(self.fast, -CLIP, CLIP)
        return (z if self.extra is None else z + self.extra) * ivol


def with_short_sellers(r: Ranking, feats: Mapping[str, np.ndarray], ok: np.ndarray, weight: float) -> Ranking:
    """The ranking with one more group: a share that many investors sell short counts as worse. The part sold short and
    the days it would take to buy it back count alike, the change since the last report half. `weight` compares the group
    with all slow signals together. Without a report, as before 2018, everything stays as it is."""
    v = -2 * (rank_gpu(feats["short_part"], ok) + rank_gpu(feats["short_days"], ok) + 0.5 * rank_gpu(feats["short_change"], ok))
    v = np.where(ok, v, np.nan)
    known = np.flatnonzero(np.abs(np.nan_to_num(v)).max(axis=1) > 0)
    part = np.full(ok.shape, np.nan, np.float32)
    part[known] = weight * (v[known] - np.nanmean(v[known], axis=1, keepdims=True)) / np.nanstd(v[known], axis=1, keepdims=True)
    return replace(r, slow=r.slow + np.nan_to_num(part), parts={**r.parts, SELLERS: part})


def with_analyst(r: Ranking, extra: np.ndarray) -> Ranking:
    """The ranking plus what the own analyst expects after a press release (src/runtime/record.py). `extra` [day, company]
    is 0 for all companies without a recent one."""
    return replace(r, extra=extra, parts={**r.parts, ANALYST: extra})


def quarter_starts(days: pd.DatetimeIndex, first: int) -> list[int]:
    q = days.to_period("Q")
    new = np.flatnonzero(np.r_[True, q[1:] != q[:-1]])
    return sorted({first, *new[new > first].tolist()})


def daily_ic(x: np.ndarray, t: np.ndarray, ry: np.ndarray, norm: np.ndarray, count: np.ndarray) -> np.ndarray:
    """Rank correlation of one signal with the later return, per day."""
    T = len(norm)
    den = np.sqrt(np.bincount(t, x * x, T)) * norm
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.bincount(t, x * ry, T) / den
    return np.where((count >= 100) & (den > 1e-6), c, np.nan)


def _standardise(v: np.ndarray, t: np.ndarray, T: int) -> np.ndarray:
    n = np.maximum(np.bincount(t, minlength=T), 1)
    mu = np.bincount(t, v, T) / n
    sd = np.sqrt(np.maximum(np.bincount(t, v * v, T) / n - mu * mu, 0))
    return ((v - mu[t]) / np.maximum(sd[t], 1e-6)).astype(np.float32)


def rank_companies(tab: Table, y: dict[int, np.ndarray], ok: np.ndarray, days: pd.DatetimeIndex,
                   without: tuple[str, ...] = ()) -> Ranking:
    """`without`: groups or single signals to leave out (to measure what they contribute)."""
    T = tab.shape[0]
    known = set(tab.names) - set(without)
    prior = {g: {f: w for f, w in fs.items() if f in known} for g, fs in PRIOR.items() if g not in without}
    judge = {}
    for s, h in JUDGE.items():
        seen = ok & np.isfinite(y[h])
        ry = rank_gpu(y[h], seen)
        judge[s] = (h, ry[tab.t, tab.j], np.sqrt((ry ** 2).sum(1)), seen.sum(1))

    def history(x: np.ndarray, s: str) -> np.ndarray:
        h, ry, norm, count = judge[s]
        return daily_ic(x, tab.t, ry, norm, count)

    def trust(ic: np.ndarray, a: int, h: int) -> float:
        past = ic[:max(a - h, 0)]                    # only forecasts whose window has closed
        past = past[np.isfinite(past)]
        return float(np.clip(1 + newey_west_t(past, h) / 2, 0, 2)) if len(past) >= 250 else 1.0

    starts = quarter_starts(days, max(int(days.searchsorted(pd.Timestamp(FIRST))), int(tab.t.min())))
    bounds = np.searchsorted(tab.t, starts + [T])
    log, parts = [], {}
    total = {"slow": np.zeros(len(tab.t), np.float32), "fast": np.zeros(len(tab.t), np.float32)}
    for g, fs in prior.items():
        s = speed(g)
        h = JUDGE[s]
        v = np.zeros(len(tab.t), np.float32)
        x = {f: tab.column(f) for f in fs}
        records = {f: history(np.sign(w) * x[f], s) for f, w in fs.items()}
        for a, i, j in zip(starts, bounds[:-1], bounds[1:]):
            for f, w in fs.items():
                k = trust(records[f], a, h)
                v[i:j] += w * k * x[f][i:j]
                log.append((days[a], g, f, w, k))
        v = _standardise(v, tab.t, T)
        rec = history(v, s)
        for a, i, j in zip(starts, bounds[:-1], bounds[1:]):
            k = trust(rec, a, h)
            v[i:j] *= k
            log.append((days[a], g, "", 1.0, k))
        parts[g] = v
        total[s] += v
    out = {}
    for s in total:                                  # same scale every day; parts keep adding up
        z = total[s]
        n = np.maximum(np.bincount(tab.t, minlength=T), 1)
        sd = np.sqrt(np.maximum(np.bincount(tab.t, z * z, T) / n - (np.bincount(tab.t, z, T) / n) ** 2, 1e-9))
        for g in parts:
            if speed(g) == s:
                parts[g] = tab.grid(parts[g] / sd[tab.t])
        out[s] = tab.grid(_standardise(z, tab.t, T))
    return Ranking(slow=out["slow"], fast=out["fast"], parts=parts,
                   weights=pd.DataFrame(log, columns=["date", "group", "signal", "prior", "trust"]))
