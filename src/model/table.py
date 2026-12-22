"""One long table of ranked features, and the measures used to judge a signal."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import machine
from src.features.model_input import Inputs


@dataclass
class Table:
    """Long format: one row per (decision day, tradable company)."""
    x: np.ndarray            # [rows, features] ranks in [-0.5, 0.5], missing = 0
    t: np.ndarray
    j: np.ndarray
    names: list[str]
    shape: tuple[int, int]

    def grid(self, v: np.ndarray) -> np.ndarray:
        out = np.full(self.shape, np.nan, np.float32)
        out[self.t, self.j] = v
        return out


def rank_gpu(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Same result as panel.rank_rows, computed on the GPU."""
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
    names = list(inp.feats)
    x = np.empty((len(t), len(names)), np.float32)
    for k, n in enumerate(names):
        x[:, k] = rank_gpu(inp.feats[n], ok)[t, j]
    return Table(x=x, t=t, j=j, names=names, shape=inp.m.shape)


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
