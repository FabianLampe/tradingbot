"""News side of the model input.

Every headline has already been turned into a tone and a 384-dimensional
meaning vector (text_encoder). This module answers three questions per company
and decision day:

  1. How much is being written, compared with what is normal for the company?
  2. How does it sound, and is that better or worse than before? What are
     analysts doing (ratings, price targets), what did the company file?
  3. Which *kind* of news was followed by gains or losses in the past? That is
     learned from the meaning vectors ("news alpha"), strictly walk-forward:
     the weights used in a quarter come only from returns that were complete
     before the quarter began.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import machine
from src.data import calendar, news_archive, sec_events
from src.features.panel import Market, lag, roll_mean, roll_sum
from src.features.text_encoder import EMB_DIM, EncodedStore
from src.features.text_rules import PATTERNS, target_move, unpack

MAX_TAGS = 10          # articles about more companies than this are market wraps
FULL_MOVE = 0.20       # a price target changed by this much counts as entirely good or bad


@dataclass
class NewsDays:
    """One row per (decision day, company) with at least one headline."""
    t: np.ndarray            # row in Market.days
    j: np.ndarray            # column in Market.ids
    count: np.ndarray
    tone: np.ndarray         # mean P(positive) - P(negative)
    strong: np.ndarray       # share of clearly positive or negative headlines
    flags: np.ndarray        # [n, len(PATTERNS)] number of matching headlines
    emb: np.ndarray          # [n, 384] mean meaning vector


def company_news(m: Market, archive: pd.DataFrame | None = None) -> pd.DataFrame:
    """Archive rows of the panel's companies with decision row/column attached."""
    n = news_archive.load() if archive is None else archive
    col = {s: i for i, s in enumerate(m.ids)}
    n = n[n["symbol"].isin(col) & (n["known_at"] >= pd.Timestamp(m.days[0], tz="UTC"))]
    day = calendar.decision_day(n["known_at"], n["date_only"], m.days)
    n = n[day.notna().to_numpy()].copy()
    n["t"] = m.days.get_indexer(day.dropna())
    n["j"] = n["symbol"].map(col).to_numpy()
    return n


def headline_tone(news: pd.DataFrame, store: EncodedStore, pos: np.ndarray) -> np.ndarray:
    """P(positive) - P(negative) of each headline; `pos` = its row in the store.

    A language model cannot compare numbers: FinBERT reads "Adjusts Price Target to
    $52 From $95" as good news. Where a headline states both price targets, their
    ratio (and an upgrade or downgrade in the same headline) replaces its verdict.
    """
    tone = (store.tone[pos, 0].astype(np.float32) - store.tone[pos, 1].astype(np.float32))
    names = list(PATTERNS)
    f = unpack(news["flags"].to_numpy())
    rows = np.flatnonzero(f[:, names.index("target_up")] + f[:, names.index("target_down")])
    move = target_move(news["title"].iloc[rows])
    rows, move = rows[np.isfinite(move)], move[np.isfinite(move)]
    rating = f[rows, names.index("upgrade")] - f[rows, names.index("downgrade")]
    tone[rows] = np.clip(move / FULL_MOVE + rating, -1, 1)
    return tone


def aggregate(m: Market, news: pd.DataFrame, store: EncodedStore | None = None) -> NewsDays:
    """Collapse headlines to company-days (articles about few companies weigh more)."""
    import torch
    store = store or EncodedStore()
    n = news[news["n_tags"] <= MAX_TAGS]
    pos = store.locate(n["key"].to_numpy())
    n, pos = n[pos >= 0], pos[pos >= 0]
    N = len(m.ids)
    code = n["t"].to_numpy(np.int64) * N + n["j"].to_numpy(np.int64)
    uniq, inv = np.unique(code, return_inverse=True)
    w = 1.0 / np.sqrt(n["n_tags"].to_numpy(np.float32))
    s = headline_tone(n, store, pos)
    wsum = np.bincount(inv, w, len(uniq))
    flags = unpack(n["flags"].to_numpy())
    fl = np.stack([np.bincount(inv, flags[:, k], len(uniq)) for k in range(flags.shape[1])], 1)
    dev = machine.device()
    emb = torch.zeros((len(uniq), EMB_DIM), device=dev)
    with machine.fixed_order():
        for a in range(0, len(pos), 400_000):
            sl = slice(a, a + 400_000)
            e = torch.from_numpy(store.emb[pos[sl]]).to(dev).float() * torch.from_numpy(w[sl]).to(dev)[:, None]
            emb.index_add_(0, torch.from_numpy(inv[sl]).to(dev), e)
    emb /= torch.from_numpy(wsum.astype(np.float32)).to(dev)[:, None]
    return NewsDays(
        t=(uniq // N).astype(np.int64), j=(uniq % N).astype(np.int64),
        count=np.bincount(inv, minlength=len(uniq)).astype(np.float32),
        tone=(np.bincount(inv, w * s, len(uniq)) / wsum).astype(np.float32),
        strong=(np.bincount(inv, w * (np.abs(s) > 0.5), len(uniq)) / wsum).astype(np.float32),
        flags=fl.astype(np.float32), emb=emb.half().cpu().numpy())


def _grid(m: Market, nd: NewsDays, v: np.ndarray) -> np.ndarray:
    out = np.zeros(m.shape, np.float32)
    out[nd.t, nd.j] = v
    return out


def news_features(m: Market, nd: NewsDays) -> dict[str, np.ndarray]:
    """Counts, tone and analyst actions. Rows are decision days already: the news
    of row t was public before 08:30 on day t, so nothing is shifted here."""
    cnt = _grid(m, nd, nd.count)
    tone = _grid(m, nd, nd.tone * np.minimum(nd.count, 5))
    wgt = _grid(m, nd, np.minimum(nd.count, 5))
    f: dict[str, np.ndarray] = {}
    base = roll_sum(cnt, 126, 1) / 126
    for n in (1, 5, 21):
        f[f"news_n_{n}"] = np.log((roll_sum(cnt, n, 1) + 0.5) / (base * n + 0.5))
    level = {}
    for n in (1, 5, 21, 126):
        level[n] = roll_sum(tone, n, 1) / (roll_sum(wgt, n, 1) + 1.0)
        if n < 126:
            f[f"tone_{n}"] = level[n]
    f["tone_change"] = level[5] - level[126]
    f["tone_trend"] = level[21] - level[126]
    for k, name in enumerate(PATTERNS):
        g = _grid(m, nd, np.minimum(nd.flags[:, k], 3))
        f[f"n_{name}"] = roll_sum(g, 10, 1)
    f["analyst_net"] = (f["n_upgrade"] - f["n_downgrade"]) + 0.5 * (f["n_target_up"] - f["n_target_down"])
    f["earn_net"] = (f["n_beat"] - f["n_miss"]) + (f["n_guide_up"] - f["n_guide_down"])
    return f


# --------------------------------------------------------- learned part ----

def quarter_starts(days: pd.DatetimeIndex, first: str) -> list[int]:
    q = days.to_period("Q")
    starts = np.flatnonzero(np.r_[True, q[1:] != q[:-1]])
    return [int(s) for s in starts if days[s] >= pd.Timestamp(first)]


def news_alpha(m: Market, nd: NewsDays, target: np.ndarray, horizon: int,
               first: str = "2013-07-01", emb: np.ndarray | None = None,
               lam: float = 3000.0, half_life: float = 750.0) -> np.ndarray:
    """Expected company-specific return (in sigmas) implied by the day's news.

    Ridge regression from the meaning vector, tone and event flags of all news
    days so far to the return over the following `horizon` days. Refit every
    quarter on rows whose return window had closed; older rows fade slowly.
    """
    import torch
    dev = machine.device()
    extra = np.column_stack([nd.tone, nd.strong, np.log1p(nd.count), np.minimum(nd.flags, 2)]).astype(np.float32)
    vec = nd.emb if emb is None else emb
    y = target[nd.t, nd.j]
    ok = np.isfinite(y)
    order = np.argsort(nd.t, kind="stable")
    t_sorted = nd.t[order]

    def block(lo: int, hi: int):
        """Input rows lo..hi in time order; built piece by piece to save GPU memory."""
        o = order[lo:hi]
        e = torch.from_numpy(vec[o]).to(dev).double() * 4.0
        return torch.cat([e, torch.from_numpy(extra[o]).to(dev).double()], 1)

    yt = torch.from_numpy(np.where(ok, y, 0.0)[order]).to(dev).double()
    okt = torch.from_numpy(ok[order]).to(dev)
    out = torch.zeros(len(order), device=dev, dtype=torch.float64)
    p = vec.shape[1] + extra.shape[1]
    # Running weighted sums: when time moves on, old rows fade by a common
    # factor and only the newly completed rows are added.
    s_w = torch.zeros((), device=dev, dtype=torch.float64)
    s_y = torch.zeros((), device=dev, dtype=torch.float64)
    s_x = torch.zeros(p, device=dev, dtype=torch.float64)
    s_xy = torch.zeros(p, device=dev, dtype=torch.float64)
    s_xx = torch.zeros((p, p), device=dev, dtype=torch.float64)
    done, prev, rows = 0, None, 0
    starts = quarter_starts(m.days, first)
    for a, b in zip(starts, starts[1:] + [len(m.days)]):
        upto = int(np.searchsorted(t_sorted, a - horizon))          # return window closed
        if prev is not None:
            fade = 0.5 ** ((a - prev) / half_life)
            s_w, s_y, s_x, s_xy, s_xx = (v * fade for v in (s_w, s_y, s_x, s_xy, s_xx))
        for lo in range(done, upto, 60_000):
            hi = min(lo + 60_000, upto)
            age = torch.from_numpy((a - t_sorted[lo:hi]).astype(np.float64)).to(dev)
            w = 0.5 ** (age / half_life) * okt[lo:hi]
            xn, yn = block(lo, hi), yt[lo:hi]
            xw = xn * w[:, None]
            s_w, s_y, s_x = s_w + w.sum(), s_y + (w * yn).sum(), s_x + xw.sum(0)
            s_xy, s_xx = s_xy + xw.T @ yn, s_xx + xw.T @ xn
        rows += int(okt[done:upto].sum())
        done, prev = upto, a
        i, k = np.searchsorted(t_sorted, [a, b])
        if rows < 5000 or i == k:
            continue
        mu, ym = s_x / s_w, s_y / s_w
        g = s_xx - s_w * torch.outer(mu, mu) + lam * torch.eye(p, device=dev, dtype=torch.float64)
        coef = torch.linalg.solve(g, s_xy - s_w * mu * ym)
        for lo in range(i, k, 60_000):
            hi = min(lo + 60_000, k)
            out[lo:hi] = (block(lo, hi) - mu) @ coef
    res = np.zeros(len(order), np.float32)
    res[order] = out.cpu().numpy()
    return res


def spread_alpha(m: Market, nd: NewsDays, alpha: np.ndarray, half_life: float = 3.0,
                 window: int = 15) -> np.ndarray:
    """Turn per-news-day predictions into a daily signal that fades with age."""
    g = _grid(m, nd, alpha)
    out = np.zeros_like(g)
    decay = 0.5 ** (1.0 / half_life)
    acc = np.zeros(g.shape[1], np.float32)
    old = decay ** window
    for t in range(len(g)):
        acc = acc * decay + g[t]
        if t >= window:
            acc = acc - old * g[t - window]
        # no news left in the window: exactly zero, not a rounding remainder
        out[t] = np.where(np.abs(acc) < 1e-5, 0.0, acc)
    return out


# ------------------------------------------------------------ SEC filings ----

def filing_features(m: Market, res: np.ndarray, events: pd.DataFrame | None = None
                    ) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Earnings reaction, time since/until earnings and other 8-K events.

    Also returns the matrix of earnings days (decision row of the release).
    """
    ev = sec_events.load() if events is None else events
    col = {s: i for i, s in enumerate(m.ids)}
    ev = ev[ev["symbol"].isin(col)]
    day = calendar.decision_day(ev["known_at"], pd.Series(False, index=ev.index), m.days)
    ev = ev[day.notna().to_numpy()].copy()
    ev["t"] = m.days.get_indexer(day.dropna())
    ev["j"] = ev["symbol"].map(col).to_numpy()
    T, N = m.shape

    def grid(items: tuple[str, ...]) -> np.ndarray:
        g = np.zeros((T, N), np.float32)
        d = ev[ev["item"].isin(items)]
        g[d["t"], d["j"]] = 1
        return g

    f: dict[str, np.ndarray] = {}
    earn = grid(("2.02",))
    # Released during trading hours: the price reacted the day before `t` already.
    local = ev["known_at"].dt.tz_convert(calendar.NY)
    late = ev[(ev["item"] == "2.02") & (local.dt.hour * 60 + local.dt.minute).between(8 * 60 + 30, 15 * 60 + 59)]
    intraday = np.zeros((T, N), bool)
    intraday[late["t"], late["j"]] = True

    r0 = np.nan_to_num(res)
    prev = np.vstack([np.zeros((1, N), np.float32), r0[:-1]])
    react = np.where(earn > 0, r0 + np.where(intraday, prev, 0), 0.0)     # known at close t
    # carry the last reaction forward and count its age in trading days
    last, age = np.zeros((T, N), np.float32), np.full((T, N), 999.0, np.float32)
    cur, a = np.zeros(N, np.float32), np.full(N, 999.0, np.float32)
    drift, dr = np.zeros((T, N), np.float32), np.zeros(N, np.float32)
    for t in range(T):
        new = earn[t] > 0
        cur = np.where(new, react[t], cur)
        a = np.where(new, 0, a + 1)
        dr = np.where(new, 0, dr + r0[t])
        last[t], age[t], drift[t] = cur, a, dr
    fresh = np.where(age < 63, 1.0, 0.0)
    f["ear"] = last * fresh * 0.5 ** (age / 30)
    f["ear_fresh"] = np.where(age < 10, last, 0.0)
    f["ear_drift"] = np.where(age < 63, drift, 0.0)
    f["earn_age"] = np.minimum(age, 80)
    f = {k: lag(v.astype(np.float32)) for k, v in f.items()}

    # Next release is expected 52 weeks after the matching one of last year.
    soon = np.zeros((T, N), np.float32)
    for shift, val in ((252, 1.0),):
        fut = pd.DataFrame(earn).rolling(6, min_periods=1).max().to_numpy(np.float32)
        src = np.vstack([fut[5:], np.zeros((5, N), np.float32)])           # within next 5 days, a year ago
        soon[shift:] = src[:-shift] * val
    f["earn_soon"] = soon * (np.nan_to_num(f["earn_age"], nan=99) > 30)
    f["earn_now"] = earn                       # results came out since yesterday's 08:30

    for name, items in {"sec_mgmt": ("5.02",), "sec_deal": ("1.01", "2.01"),
                        "sec_trouble": ("1.02", "1.03", "1.05", "2.05", "2.06", "3.01", "4.01", "4.02"),
                        "sec_debt": ("2.03",), "sec_other": ("7.01", "8.01")}.items():
        f[name] = roll_sum(grid(items), 10, 1)
    any_event = (sum(grid((i,)) for i in sec_events.ITEMS) > 0).astype(np.float32)
    f["sec_n"] = roll_sum(any_event, 21, 1) - roll_sum(any_event, 252, 1) / 12
    return f, earn


def news_split_returns(m: Market, res: np.ndarray, nd: NewsDays, earn: np.ndarray) -> dict[str, np.ndarray]:
    """Moves with and without news behave differently: moves backed by news tend
    to go on, moves without any news tend to be reversed (Chan 2003)."""
    cnt = _grid(m, nd, nd.count)
    usual = roll_mean(cnt, 63, 1)
    loud = (cnt > np.maximum(2 * usual, 1.0)) | (earn > 0)
    r0 = np.nan_to_num(res)
    f = {}
    for n in (5, 21):
        f[f"res_news_{n}"] = roll_sum(np.where(loud, r0, 0.0), n, 1)
        f[f"res_quiet_{n}"] = roll_sum(np.where(loud, 0.0, r0), n, 1)
    return {k: lag(v) for k, v in f.items()}
