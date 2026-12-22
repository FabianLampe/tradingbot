"""Who influences whom: a network of companies, rebuilt every month.

Three kinds of links, all measured on the past only:

  returns   companies whose prices react to the same things (correlation of
            daily returns over the last year, after removing the market)
  news      companies that journalists mention in the same articles
  industry  companies in the same line of business

The network carries information from one company to another: if Nvidia's
suppliers and competitors have moved, or got good news, and a closely linked
company has not reacted yet, that gap is a signal of its own. The portfolio uses
the same links so that it does not take one bet five times.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import machine
from src.features.panel import Market, daily_returns

WINDOW = 252
NEIGHBOURS = 15


@dataclass
class Graph:
    """The strongest links per company: idx[b, i] are the companies that matter
    for company i in block b, w[b, i] their weights (sum 1, or all 0)."""
    name: str
    starts: np.ndarray            # first decision row of each block
    idx: np.ndarray               # [blocks, N, k] int32
    w: np.ndarray                 # [blocks, N, k] float32

    def block(self, t: int) -> int:
        return max(0, int(np.searchsorted(self.starts, t, side="right")) - 1)


def _blocks(days: pd.DatetimeIndex, first: int = 126) -> np.ndarray:
    """First trading day of every month: the same dates in the backtest and live."""
    month = days.to_period("M")
    new = np.flatnonzero(np.r_[True, month[1:] != month[:-1]])
    return new[new >= first]


def _top(c, k: int = NEIGHBOURS):
    """Keep the k strongest links of each row of a dense GPU matrix."""
    import torch
    c = torch.nan_to_num(c, nan=0.0).clamp_min(0.0)
    c.fill_diagonal_(0.0)
    # equally strong links: always the same choice, not whatever the GPU returns first
    c = c + (c > 0) * torch.linspace(1e-5, 0.0, c.shape[1], device=c.device)
    v, i = c.topk(k, dim=1)
    v = v / v.sum(1, keepdim=True).clamp_min(1e-12)
    return i.int().cpu().numpy(), v.float().cpu().numpy()


def _stack(name: str, starts: np.ndarray, parts: list) -> Graph:
    return Graph(name, starts, np.stack([p[0] for p in parts]), np.stack([p[1] for p in parts]))


def return_graph(m: Market, beta: np.ndarray, min_corr: float = 0.10) -> Graph:
    import torch
    dev = machine.device()
    r = daily_returns(m)
    mk = np.nanmean(np.where(m.member, r, np.nan), axis=1, keepdims=True)
    e = np.clip(r - np.nan_to_num(beta, nan=1.0) * np.nan_to_num(mk), -0.15, 0.15)
    e = torch.from_numpy(e.astype(np.float32)).to(dev)
    alive = torch.from_numpy(m.member).to(dev)
    starts, out = _blocks(m.days), []
    for a in starts:
        x = e[max(0, a - WINDOW):a]
        ok = torch.isfinite(x)
        use = (ok.float().mean(0) > 0.6) & alive[max(0, a - 21):a + 1].any(0)
        z = torch.where(ok, x, torch.zeros_like(x))
        z = z - z.mean(0)
        z = z / z.norm(dim=0).clamp_min(1e-9)
        c = z.T @ z
        out.append(_top(torch.where(use[:, None] & use[None, :] & (c > min_corr), c, torch.zeros_like(c))))
    return _stack("returns", starts, out)


def news_pairs(news: pd.DataFrame, max_tags: int = 10) -> pd.DataFrame:
    """All ordered pairs of companies that share an article."""
    n = news.loc[(news["n_tags"] >= 2) & (news["n_tags"] <= max_tags), ["key", "t", "j"]]
    size = n.groupby(["key", "t"])["j"].transform("size")
    n = n[size >= 2].assign(w=(1.0 / (size[size >= 2] - 1)).astype(np.float32))
    p = n.merge(n[["key", "t", "j"]], on=["key", "t"], suffixes=("", "2"))
    return p.loc[p["j"] != p["j2"], ["t", "j", "j2", "w"]]


def news_graph(m: Market, news: pd.DataFrame, min_links: float = 2.0) -> Graph:
    import torch
    dev = machine.device()
    N = len(m.ids)
    p = news_pairs(news).sort_values("t")
    t = p["t"].to_numpy()
    code = torch.from_numpy(p["j"].to_numpy(np.int64) * N + p["j2"].to_numpy(np.int64)).to(dev)
    w = torch.from_numpy(p["w"].to_numpy(np.float32)).to(dev)
    alive = torch.from_numpy(m.member).to(dev)
    starts, out = _blocks(m.days), []
    for a in starts:
        lo, hi = np.searchsorted(t, [a - WINDOW, a])
        c = torch.zeros(N * N, device=dev)
        with machine.fixed_order():
            c.index_add_(0, code[lo:hi], w[lo:hi])
        c = torch.round(c.reshape(N, N), decimals=3)           # sums that are equal on paper are equal here too
        c = torch.where(c >= min_links, c, torch.zeros_like(c))
        s = c.sum(1).sqrt()
        c = c / (s[:, None] * s[None, :]).clamp_min(1e-9)      # famous names link to everybody
        c = c * alive[max(0, a - 21):a + 1].any(0)[None, :]
        out.append(_top(c))
    return _stack("news", starts, out)


def industry_graph(m: Market) -> Graph:
    """Competitors in the same line of business; big ones count more."""
    import torch
    dev = machine.device()
    ind = torch.from_numpy(m.industry).to(dev)
    sec = torch.from_numpy(m.sector).to(dev)
    same = (ind[:, None] == ind[None, :]).float()
    sect = (sec[:, None] == sec[None, :]).float()
    alive = torch.from_numpy(m.member).to(dev)
    size = torch.from_numpy(np.nan_to_num(np.sqrt(m.adv))).to(dev)
    starts, out = _blocks(m.days), []
    for a in starts:
        here = alive[max(0, a - 21):a + 1].any(0).float() * size[a]
        c = same * here[None, :]
        c.fill_diagonal_(0.0)
        few = (c > 0).sum(1) < 3
        c[few] = sect[few] * here[None, :]
        out.append(_top(c))
    return _stack("industry", starts, out)


def blend(graphs: list[Graph], weights: list[float], k: int = 20) -> Graph:
    """Average of several networks; missing links in one are filled by the others."""
    import torch
    dev = machine.device()
    N = graphs[0].idx.shape[1]
    out = []
    for b in range(len(graphs[0].starts)):
        c = torch.zeros((N, N), device=dev)
        with machine.fixed_order():
            for g, wt in zip(graphs, weights):
                c.scatter_add_(1, torch.from_numpy(g.idx[b]).to(dev).long(), wt * torch.from_numpy(g.w[b]).to(dev))
        out.append(_top(c, k))
    return _stack("blend", graphs[0].starts, out)


def propagate(g: Graph, x: np.ndarray) -> np.ndarray:
    """Weighted average of the neighbours' values for every company and day."""
    import torch
    dev = machine.device()
    xt = torch.from_numpy(np.asarray(x, np.float32)).to(dev)
    ok = torch.isfinite(xt)
    xt = torch.where(ok, xt, torch.zeros_like(xt))
    ok = ok.float()
    out = torch.full_like(xt, float("nan"))
    bounds = list(g.starts) + [len(x)]
    for b, (a, e) in enumerate(zip(bounds[:-1], bounds[1:])):
        i, w = torch.from_numpy(g.idx[b]).to(dev).long(), torch.from_numpy(g.w[b]).to(dev)
        num = (xt[a:e][:, i] * w).sum(2)
        den = (ok[a:e][:, i] * w).sum(2)
        out[a:e] = torch.where(den > 0.2, num / den.clamp_min(1e-6), torch.full_like(num, float("nan")))
    return out.cpu().numpy()
