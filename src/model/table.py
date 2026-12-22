"""Ranked features in long format, and the measures used to judge a signal."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import machine
from src.features.model_input import Inputs


@dataclass
class Table:
    """Long format: one row per (decision day, tradable company)."""
    feats: Mapping[str, np.ndarray]
    ok: np.ndarray           # which companies count on which day
    t: np.ndarray
    j: np.ndarray

    @property
    def names(self) -> list[str]:
        return list(self.feats)

    @property
    def shape(self) -> tuple[int, int]:
        return self.ok.shape

    def column(self, name: str) -> np.ndarray:
        """One feature as ranks in [-0.5, 0.5], missing = 0. Computed when asked for: all of them together take 2 GB."""
        return rank_gpu(self.feats[name], self.ok)[self.t, self.j]

    def grid(self, v: np.ndarray) -> np.ndarray:
        out = np.full(self.shape, np.nan, np.float32)
        out[self.t, self.j] = v
        return out


def rank_gpu(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Same result as panel.rank_rows, computed on the GPU: four years at a time, to save memory."""
    return np.concatenate([_rank(x[a:a + 1000], mask[a:a + 1000]) for a in range(0, max(len(x), 1), 1000)])


def _rank(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    import torch
    dev = machine.device()
    v = torch.from_numpy(np.asarray(x, np.float32)).to(dev)
    ok = torch.from_numpy(mask).to(dev) & torch.isfinite(v)
    v = torch.where(ok, v, torch.full_like(v, float("inf")))
    s, order = v.sort(dim=1)
    n = ok.sum(1, keepdim=True)
    T, N = v.shape
    pos = torch.arange(N, device=dev, dtype=torch.float32).expand(T, N)
    new = torch.ones_like(s, dtype=torch.bool)
    new[:, 1:] = s[:, 1:] != s[:, :-1]
    run = new.long().cumsum(1) - 1
    cnt = torch.zeros_like(s).scatter_add_(1, run, torch.ones_like(s))
    tot = torch.zeros_like(s).scatter_add_(1, run, pos)
    avg = (tot / cnt.clamp_min(1)).gather(1, run)
    r = torch.zeros_like(s).scatter_(1, order, avg)
    out = (r - (n - 1) / 2) / (n - 1).clamp_min(1)
    return torch.where(ok, out, torch.zeros_like(out)).cpu().numpy()


def make_table(inp: Inputs, start: str = "2012-12-31") -> Table:
    ok = inp.ok.copy()
    ok[:int(inp.m.days.searchsorted(pd.Timestamp(start)))] = False
    t, j = np.nonzero(ok)
    return Table(feats=inp.feats, ok=ok, t=t, j=j)


def rank_ic(pred: np.ndarray, y: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    ok = np.isfinite(pred) & np.isfinite(y)
    if mask is not None:
        ok &= mask
    a, b = rank_gpu(pred, ok), rank_gpu(y, ok)
    c = (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1) + 1e-12)
    return np.where(ok.sum(1) >= 100, c, np.nan)


def newey_west_t(x: np.ndarray, lags: int) -> float:
    x = x[np.isfinite(x)]
    if len(x) < 60:
        return float("nan")
    e = x - x.mean()
    v = (e @ e) / len(e)
    for l in range(1, lags + 1):
        v += 2 * (1 - l / (lags + 1)) * (e[l:] @ e[:-l]) / len(e)
    return float(x.mean() / np.sqrt(max(v, 1e-18) / len(x)))
