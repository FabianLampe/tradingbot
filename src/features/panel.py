"""Price side of the model input: matrices of shape [decision day, company].

Row `t` of every feature holds only what was known at 08:30 New York time on
trading day `t`, i.e. prices up to the close of day t-1. The return the model
has to predict starts at the opening auction of day `t`.

Before anything is learned, each company's return is split into what the whole
market and its industry did and what was specific to the company. Only the
specific part can be predicted from company news, and only that part is what a
long/short portfolio earns.
"""
from __future__ import annotations

from collections.abc import MutableMapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import machine
from src.data import calendar, sec_events, universe, us_universe
from src.storage import db

FIRST_DAY = "2011-12-23"
MIN_HISTORY = 126          # trading days of prices before a company is tradable
UNIVERSE_SIZE = 1500       # most traded companies of the day
MIN_PRICE = 5.0            # quoted price in USD at the time; below that spreads explode
REPORT_WINDOW = 280        # trading days within which results must have been filed
BREAK = 8.0                # a price this many times higher or lower than the day before is no price move


@dataclass
class Market:
    days: pd.DatetimeIndex   # decision days; the last one may lie in the future
    ids: list[str]
    ao: np.ndarray           # open, adjusted for splits and dividends
    ac: np.ndarray           # close, adjusted
    px: np.ndarray           # close as quoted
    dvol: np.ndarray         # traded value in USD
    hi: np.ndarray           # adjusted high
    lo: np.ndarray           # adjusted low
    member: np.ndarray       # part of the trading universe on that day (bool)
    sp500: np.ndarray        # index member on that day (bool)
    adv: np.ndarray          # mean traded value of the last 63 days, known that day
    sector: np.ndarray       # sector code per company
    industry: np.ndarray     # industry code per company
    sector_names: list[str]
    industry_names: list[str]
    bench: pd.DataFrame      # SPY: ao, ac

    @property
    def shape(self) -> tuple[int, int]:
        return self.ao.shape

    def index(self, symbol: str) -> int:
        return self.ids.index(symbol)


def _read(symbol: str) -> pd.DataFrame | None:
    try:
        df = db.read_prices(symbol)
    except FileNotFoundError:
        return None
    return df if len(df) >= 60 else None


def _adjustment(f: pd.DataFrame) -> np.ndarray:
    """Dividend factor adj_close/close without booking errors.

    For some spin-offs Yahoo corrects the price *and* counts the spin-off as a
    dividend (Danaher 2016). The factor then jumps although the quoted price did
    not move, which would look like a +60 % day. Such jumps are taken out.
    """
    k = (f["adj_close"] / f["close"]).to_numpy(np.float64).copy()
    c = f["close"].to_numpy(np.float64)
    if len(k) < 2:
        return k
    jump = k[1:] / k[:-1]
    raw = c[1:] / c[:-1]
    wrong = (np.abs(np.log(jump)) > 0.12) & (np.abs(raw * jump - 1) > np.abs(raw - 1) + 0.05)
    for i in np.flatnonzero(wrong):
        k[:i + 1] *= jump[i]
    return k


def load_market(until=None, ids: list[str] | None = None) -> Market:
    """All price matrices. `until` = last decision day (default: next session)."""
    reg = us_universe.registry()
    reg = reg[(reg["cik"] != "") & (reg["sector"] != "")]
    ids = sorted(ids or reg.index)
    spy = db.read_prices("SPY")
    last = calendar.next_trading_day(spy.index.max()) if until is None else pd.Timestamp(until)
    days = calendar.trading_days(FIRST_DAY, last)
    shape = (len(days), len(ids))
    tables = ao, ac, px, dv, hi, lo = [np.full(shape, np.nan, np.float32) for _ in range(6)]

    def fill(j: int) -> bool:
        f = _read(ids[j])
        if f is None:
            return False
        pos = days.get_indexer(f.index)
        ok = pos >= 0
        pos, f = pos[ok], f[ok]
        k = _adjustment(f)
        ac[pos, j] = f["close"].to_numpy() * k
        px[pos, j] = f["close"].to_numpy()
        ao[pos, j] = f["open"].to_numpy() * k
        hi[pos, j] = f["high"].to_numpy() * k
        lo[pos, j] = f["low"].to_numpy() * k
        dv[pos, j] = f["close"].to_numpy() * f["volume"].to_numpy(np.float64)
        return True

    with ThreadPoolExecutor(12) as pool:                 # every file goes straight into its column of the tables
        found = np.array(list(pool.map(fill, range(len(ids)))))
    if not found.all():
        ids = [s for s, here in zip(ids, found) if here]
        for i in range(len(tables)):
            tables[i] = tables[i].compress(found, axis=1)     # keeps the layout in memory, [:, found] does not
        ao, ac, px, dv, hi, lo = tables
        shape = ao.shape
    del tables
    ao = np.where(np.isfinite(ao) & (ao > 0), ao, ac)
    info = reg.loc[ids]
    sec_names = sorted(set(info["sector"]))
    ind_names = sorted(set(info["industry"]))
    bench = pd.DataFrame({"ac": spy["adj_close"],
                          "ao": spy["open"] * spy["adj_close"] / spy["close"]}).reindex(days)
    m = Market(
        days=days, ids=ids, ao=ao, ac=ac, px=px, dvol=dv, hi=hi, lo=lo,
        member=np.zeros(shape, bool), sp500=universe.membership_mask(days, ids).to_numpy(), adv=dv,
        sector=info["sector"].map({s: i for i, s in enumerate(sec_names)}).to_numpy(np.int64),
        industry=info["industry"].map({s: i for i, s in enumerate(ind_names)}).to_numpy(np.int64),
        sector_names=sec_names, industry_names=ind_names, bench=bench)
    m.adv = lag(roll_mean(m.dvol, 63, 40))
    m.member = select_universe(m, info["cik"].to_numpy())
    return m


def _quoted_price(m: Market) -> np.ndarray:
    """Yesterday's price as it was quoted then (stored prices are split-adjusted)."""
    from src.features.fundamental_features import split_factors
    return lag((m.px * split_factors(m)[0]).astype(np.float32))


def select_universe(m: Market, cik: np.ndarray) -> np.ndarray:
    """The most traded companies of each day, using only what was known then:
    enough price history, no penny stocks, results reported to the SEC within
    the last year, one share class per company. Reviewed monthly."""
    T, N = m.shape
    seen = np.cumsum(np.isfinite(m.ac), axis=0)
    quoted = np.zeros((T, N), bool)
    quoted[1:] = np.isfinite(m.ac[:-1]) & (seen[:-1] >= MIN_HISTORY)
    ev = sec_events.load()
    col = {s: i for i, s in enumerate(m.ids)}
    ev = ev[(ev["item"] == "2.02") & ev["symbol"].isin(col)]
    day = calendar.decision_day(ev["known_at"], pd.Series(False, index=ev.index), m.days)
    ok = day.notna().to_numpy()
    g = np.zeros((T, N), np.float32)
    g[m.days.get_indexer(day[ok]), ev["symbol"][ok].map(col).to_numpy()] = 1
    # filings before the first price day count for the first months
    early = ev[ev["known_at"] < pd.Timestamp(m.days[0], tz="UTC")]
    g[0, sorted({col[s] for s in early.loc[early["known_at"] > pd.Timestamp("2011-05-01", tz="UTC"), "symbol"]})] = 1
    reports = roll_sum(g, REPORT_WINDOW, 1) > 0
    # A split the source has not worked in, or new shares after a bankruptcy: the
    # past year cannot be compared with today, so momentum and risk are meaningless.
    px = pd.DataFrame(m.px).ffill().to_numpy()
    jump = np.zeros((T, N), np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        jump[1:] = np.abs(np.log(px[1:] / px[:-1])) > np.log(BREAK)
    whole = ~(lag(roll_sum(jump, 252, 1)) > 0)
    good = quoted & reports & whole & (_quoted_price(m) >= MIN_PRICE) & np.isfinite(m.adv)
    out = np.zeros((T, N), bool)
    month = m.days.to_period("M")
    first = np.flatnonzero(np.r_[True, month[1:] != month[:-1]])
    group = pd.factorize(cik)[0]
    for a, b in zip(first, np.r_[first[1:], T]):
        v = np.where(good[a], m.adv[a], 0.0)
        order = np.argsort(-v, kind="stable")
        # the most traded share of each company; after a change of ticker Yahoo lists the same share twice
        pick = order[np.sort(np.unique(group[order], return_index=True)[1])][:UNIVERSE_SIZE]
        out[a:b, pick[v[pick] > 0]] = True
    return out & quoted & whole


# ------------------------------------------------------------- basics ----

def lag(x: np.ndarray, n: int = 1) -> np.ndarray:
    """Shift down by n rows: value of day t becomes visible on day t+n."""
    out = np.full_like(x, np.nan, dtype=np.float32)
    out[n:] = x[:-n]
    return out


def roll_sum(x: np.ndarray, n: int, min_obs: int | None = None) -> np.ndarray:
    """Trailing sum over n rows, ignoring gaps."""
    ok = np.isfinite(x)
    c = np.cumsum(np.where(ok, x, 0.0), axis=0, dtype=np.float64)
    k = np.cumsum(ok, axis=0, dtype=np.int32)
    c[n:], k[n:] = c[n:] - c[:-n], k[n:] - k[:-n]
    return np.where(k >= (min_obs or max(1, n // 2)), c, np.nan).astype(np.float32)


def roll_mean(x: np.ndarray, n: int, min_obs: int | None = None) -> np.ndarray:
    ok = np.isfinite(x)
    k = np.cumsum(ok, axis=0, dtype=np.int32)
    k[n:] = k[n:] - k[:-n]
    with np.errstate(invalid="ignore", divide="ignore"):
        return (roll_sum(x, n, min_obs) / k).astype(np.float32)


def roll_std(x: np.ndarray, n: int, min_obs: int | None = None) -> np.ndarray:
    m, m2 = roll_mean(x, n, min_obs), roll_mean(x * x, n, min_obs)
    return np.sqrt(np.maximum(m2 - m * m, 0)).astype(np.float32)


def rank_rows(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Cross-sectional rank per day, scaled to [-0.5, 0.5]; missing -> 0.

    Ties share their average rank, so a mass of identical zeros stays neutral.
    """
    v = np.where(mask & np.isfinite(x), x, np.nan)
    r = pd.DataFrame(v).rank(axis=1).to_numpy(np.float32)
    n = np.isfinite(v).sum(1, keepdims=True).astype(np.float32)
    out = (r - (n + 1) / 2) / np.maximum(n - 1, 1)
    return np.where(np.isfinite(out), out, 0.0).astype(np.float32)


# ------------------------------------------------- company-specific returns ----

def daily_returns(m: Market) -> np.ndarray:
    prev = np.full_like(m.ac, np.nan)
    prev[1:] = m.ac[:-1]
    with np.errstate(invalid="ignore", divide="ignore"):
        r = m.ac / prev - 1
    return np.clip(r, -0.95, 3.0)


def residual_returns(m: Market, window: int = 252, factors: int = 12, step: int = 21,
                     device: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Daily return minus the part explained by common factors.

    The factors are principal components of the previous `window` days (market,
    sectors, styles); loadings used on day c are estimated on days before c.
    Also returns the plain market beta per company and day.
    """
    import torch
    dev = device or machine.device()
    r = torch.tensor(daily_returns(m), device=dev, dtype=torch.float32)
    T, N = r.shape
    res = torch.full((T, N), float("nan"), device=dev)
    beta = torch.full((T, N), float("nan"), device=dev)
    member = torch.tensor(m.member, device=dev)
    for a in range(60, T, step):
        b = min(a + step, T)
        lo = max(0, a - window)
        w = r[lo:a]
        ok = torch.isfinite(w)
        use = (ok.float().mean(0) > 0.6) & member[max(0, a - 126):a].any(0)
        base = (ok.float().mean(0) > 0.6)
        if int(use.sum()) < 50:
            continue
        x = torch.where(ok, w, torch.zeros_like(w)).clamp(-0.25, 0.25)
        sd = x.std(0).clamp_min(1e-4)
        z = (x - x.mean(0)) / sd
        k = min(factors, max(3, (a - lo) // 20))
        _, _, v = torch.linalg.svd(z[:, use], full_matrices=False)
        port = torch.zeros(N, k, device=dev)
        port[use] = v[:k].T
        port = port / sd[:, None]                         # weights on raw returns
        f_in = x @ port
        f_mu, f_sd = f_in.mean(0), f_in.std(0).clamp_min(1e-9)
        fz = (f_in - f_mu) / f_sd
        load = fz.T @ (x - x.mean(0)) / len(x)            # factors are orthogonal
        out = r[a:b]
        ok_o = torch.isfinite(out)
        xo = torch.where(ok_o, out, torch.zeros_like(out))
        fo = xo.clamp(-0.25, 0.25) @ port / f_sd
        e = xo - fo @ load
        res[a:b] = torch.where(ok_o & base, e, torch.full_like(e, float("nan")))
        mk = x[:, use].mean(1)
        bt = ((mk - mk.mean())[:, None] * (x - x.mean(0))).mean(0) / mk.var().clamp_min(1e-9)
        beta[a:b] = torch.where(base, 0.8 * bt + 0.2, torch.full_like(bt, float("nan")))
    return res.cpu().numpy(), beta.cpu().numpy()


# ------------------------------------------------------------- targets ----

def forward_returns(m: Market, h: int) -> np.ndarray:
    """Open of day t to open of day t+h. A company that stops trading in between
    is paid out at its last price."""
    last_close = pd.DataFrame(m.ac).ffill().to_numpy()
    exit_px = np.where(np.isfinite(m.ao), m.ao, last_close)
    out = np.full(m.shape, np.nan, np.float32)
    out[:-h] = exit_px[h:] / m.ao[:-h] - 1
    # rows whose exit lies beyond the known data are not labels yet
    known = np.isfinite(m.bench["ao"].to_numpy())
    end = np.flatnonzero(known).max()
    out[max(0, end - h + 1):] = np.nan
    return out


def neutral(y: np.ndarray, beta: np.ndarray, sector: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Remove the day's market, beta and sector moves from forward returns."""
    out = np.full_like(y, np.nan)
    ns = int(sector.max()) + 1
    for t in range(len(y)):
        ok = mask[t] & np.isfinite(y[t]) & np.isfinite(beta[t])
        if ok.sum() < 50:
            continue
        v = np.clip(y[t, ok], -0.6, 0.6)
        x = np.zeros((ok.sum(), ns + 1), np.float64)
        x[np.arange(ok.sum()), sector[ok]] = 1
        x[:, -1] = beta[t, ok] - beta[t, ok].mean()
        g = x.T @ x + 0.5 * np.eye(ns + 1)
        coef = np.linalg.solve(g, x.T @ (v - v.mean()))
        e = v - v.mean() - x @ coef
        out[t, ok] = e - e.mean()
    return out


def tradable(m: Market) -> np.ndarray:
    """In the universe, enough price history, and still quoted the day before."""
    seen = np.cumsum(np.isfinite(m.ac), axis=0)
    prev_ok = np.zeros(m.shape, bool)
    prev_ok[1:] = np.isfinite(m.ac[:-1]) & (seen[:-1] >= MIN_HISTORY)
    return m.member & prev_ok


# ------------------------------------------------------------- features ----

def price_features(m: Market, res: np.ndarray, beta: np.ndarray, out: MutableMapping | None = None) -> MutableMapping:
    """Classic price signals. Every array is already lagged to the decision day. `out`: where to put them."""
    out = {} if out is None else out
    r = daily_returns(m)
    ok = np.isfinite(m.ac)
    f: dict[str, np.ndarray] = {}
    for n in (1, 5, 10, 21, 63):
        f[f"res_{n}"] = roll_sum(res, n, max(1, int(0.6 * n)))
    vol21, vol63, vol252 = roll_std(r, 21, 12), roll_std(r, 63, 30), roll_std(r, 252, 100)
    ivol = roll_std(res, 63, 30)
    logr = np.where(ok, np.log1p(np.where(np.isfinite(r), r, 0.0)), np.nan)
    s252, s126, s21 = roll_sum(logr, 252, 120), roll_sum(logr, 126, 60), roll_sum(logr, 21, 12)
    f["mom_12_1"] = (s252 - s21) / (vol252 * np.sqrt(231))
    f["mom_6_1"] = (s126 - s21) / (vol252 * np.sqrt(105))
    f["res_mom_12_1"] = (roll_sum(res, 252, 120) - roll_sum(res, 21, 12)) / (ivol * np.sqrt(231))
    f["vol_63"] = vol63
    f["ivol_63"] = ivol
    f["vol_ratio"] = vol21 / vol252
    f["beta"] = beta
    f["max_21"] = pd.DataFrame(r).rolling(21, min_periods=12).max().to_numpy(np.float32)
    hi252 = pd.DataFrame(m.ac).rolling(252, min_periods=120).max().to_numpy(np.float32)
    lo252 = pd.DataFrame(m.ac).rolling(252, min_periods=120).min().to_numpy(np.float32)
    f["off_high"] = m.ac / hi252 - 1
    f["off_low"] = m.ac / lo252 - 1
    adv21, adv252 = roll_mean(m.dvol, 21, 10), roll_mean(m.dvol, 252, 100)
    f["size"] = np.log1p(adv252)
    f["volume_21"] = np.log(adv21 / adv252)
    f["volume_1"] = np.log(np.maximum(m.dvol, 1) / adv21)
    f["illiq"] = np.log(roll_mean(np.abs(r) / np.maximum(m.dvol, 1), 63, 30) + 1e-15)
    prev = np.full_like(m.ac, np.nan)
    prev[1:] = m.ac[:-1]
    night, day = m.ao / prev - 1, m.ac / m.ao - 1
    night = night - np.nanmean(np.where(m.member, night, np.nan), axis=1, keepdims=True)
    day = day - np.nanmean(np.where(m.member, day, np.nan), axis=1, keepdims=True)
    f["night_1"], f["day_1"] = night, day
    f["night_21"], f["day_21"] = roll_sum(night, 21, 12), roll_sum(day, 21, 12)
    rng = (m.hi - m.lo) / m.ac
    f["close_in_range"] = np.where(m.hi > m.lo, (m.ac - m.lo) / (m.hi - m.lo), 0.5)
    f["range_1"] = rng / roll_mean(rng, 63, 30)
    # Same calendar month in earlier years (Heston/Sadka seasonality)
    season = [np.vstack([np.full((max(0, 252 * y - 21), m.shape[1]), np.nan, np.float32),
                         s21[:len(s21) - max(0, 252 * y - 21)]]) for y in (1, 2, 3, 4, 5)]
    with np.errstate(invalid="ignore"), np.testing.suppress_warnings() as sup:
        sup.filter(RuntimeWarning)
        f["season"] = np.nanmean(np.stack(season), axis=0).astype(np.float32)
    for k in list(f):
        out[k] = lag(f.pop(k))
    return out
