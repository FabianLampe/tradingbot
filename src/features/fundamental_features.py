"""Valuation, quality and growth of every company, compared with its own sector.

A bank and a software company cannot be compared by margins, so each ratio is
measured against the median of the sector on the same day. Reports count from
the trading day after they were filed.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np
import pandas as pd

import config
from src import machine
from src.data import fundamentals, prices
from src.features.panel import Market, lag

SPLITS = config.DATA_DIR / "raw" / "defeatbeta" / "data" / "US" / "stock_split_events.parquet"


def split_events() -> pd.DataFrame:
    """All known splits [symbol, report_date, factor]; factor 10 = ten new shares for one."""
    parts = []
    if SPLITS.exists():
        d = pd.read_parquet(SPLITS)
        two = d["split_factor"].astype(str).str.split(":", n=1, expand=True)
        k = pd.to_numeric(two[0], errors="coerce") / pd.to_numeric(two[1], errors="coerce")
        parts.append(pd.DataFrame({"symbol": d["symbol"], "report_date": pd.to_datetime(d["report_date"]), "factor": k}))
    if prices.LIVE_SPLITS.exists():
        d = pd.read_csv(prices.LIVE_SPLITS, parse_dates=["report_date"], keep_default_na=False)
        d = d.rename(columns={"split_factor": "factor"})
        if parts:                                       # the archive already has it (dates may differ by a day)
            old = parts[0][parts[0]["report_date"] >= d["report_date"].min() - pd.Timedelta(days=7)]
            near = d.reset_index().merge(old, on="symbol", suffixes=("", "_old"))
            near = near[(near["report_date"] - near["report_date_old"]).abs() <= pd.Timedelta(days=5)]
            d = d[~d.index.isin(near["index"])]
        parts.append(d[["symbol", "report_date", "factor"]])
    if not parts:
        return pd.DataFrame(columns=["symbol", "report_date", "factor"])
    d = pd.concat(parts, ignore_index=True)
    return d[np.isfinite(d["factor"]) & (d["factor"] > 0)]


def split_factors(m: Market) -> tuple[np.ndarray, np.ndarray]:
    """Per day: (factor that turns today's price basis into the price of that
    day, share-count factor of true splits up to that day)."""
    T, N = m.shape
    price, shares = np.ones((T, N), np.float64), np.ones((T, N), np.float64)
    ev = split_events()
    ev = ev[ev["symbol"].isin(m.ids)]
    col = {s: i for i, s in enumerate(m.ids)}
    for sym, day, k in zip(ev["symbol"], ev["report_date"], ev["factor"]):
        i, j = int(m.days.searchsorted(day)), col[sym]
        price[:i, j] *= k
        simple = Fraction(k).limit_denominator(20)
        if abs(float(simple) - k) < 1e-3 and (k >= 1.2 or k <= 0.8):   # else: spin-off, share count unchanged
            shares[i:, j] *= k
    return price, shares


def _latest(m: Market, d: pd.DataFrame, item: str, back: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Most recent known value per day; back=4 gives the one four quarters earlier.
    Second result: decision row on which that value became known (-1: none yet)."""
    T, N = m.shape
    x = d.loc[(d["item"] == item) & (d["t"] < T), ["j", "t", "end", "value"]]
    x = x.sort_values(["j", "t", "end"], kind="stable")
    # a late filing about an older period does not replace a newer figure
    x = x[x["end"] >= x.groupby("j")["end"].cummax()]
    x = x.drop_duplicates(["j", "t"], keep="last")
    v = x["value"].to_numpy(np.float64)
    if back:
        full = d.loc[d["item"] == item, ["j", "t", "end", "value"]].sort_values("end")
        q = x[["j", "t", "end"]].assign(want=x["end"] - pd.Timedelta(days=round(back * 91.3125)),
                                        row=np.arange(len(x))).sort_values("want")
        hit = pd.merge_asof(q, full.rename(columns={"t": "t_old", "end": "end_old", "value": "old"}),
                            left_on="want", right_on="end_old", by="j", direction="nearest",
                            tolerance=pd.Timedelta(days=20)).sort_values("row")
        v = np.where(hit["t_old"].to_numpy(np.float64) <= hit["t"].to_numpy(np.float64),
                     hit["old"].to_numpy(np.float64), np.nan)
    when = np.full((T, N), -1, np.int32)
    val = np.full((T, N), np.nan, np.float64)
    r, c = x["t"].to_numpy(np.int64), x["j"].to_numpy(np.int64)
    when[r, c] = r
    val[r, c] = v
    when = np.maximum.accumulate(when, axis=0)
    val = np.take_along_axis(val, np.maximum(when, 0), axis=0)
    val[when < 0] = np.nan
    return val, when


def _vs_sector(x: np.ndarray, m: Market, ok: np.ndarray) -> np.ndarray:
    """Distance to the sector median of the same day."""
    import torch
    dev = machine.device()
    v = torch.from_numpy(np.where(ok & np.isfinite(x), x, np.nan).astype(np.float32)).to(dev)
    out = torch.full_like(v, float("nan"))
    for s in range(int(m.sector.max()) + 1):
        c = torch.from_numpy(np.flatnonzero(m.sector == s)).to(dev)
        out[:, c] = v[:, c] - torch.nanmedian(v[:, c], dim=1, keepdim=True).values
    return out.cpu().numpy()


def fundamental_features(m: Market, ok: np.ndarray, table: pd.DataFrame | None = None) -> dict[str, np.ndarray]:
    d = fundamentals.load() if table is None else table
    d = d[d["symbol"].isin(m.ids) & (d["filed"] >= "2009-01-01")].copy()
    ready = pd.DatetimeIndex(d["filed"]) + pd.Timedelta(days=1)
    d["t"] = m.days.searchsorted(ready)
    d["j"] = d["symbol"].map({s: i for i, s in enumerate(m.ids)})
    get = {}
    for k in ("assets", "equity", "liab", "shares", "rev_ttm", "cogs_ttm", "gross_ttm", "net_ttm", "op_ttm",
              "cfo_ttm", "capex_ttm", "buyback_ttm", "net_q", "rev_q"):
        get[k], w = _latest(m, d, k)
        if k == "net_q":
            q_when = w
        if k == "shares":
            s_when = w
    prior = {k: _latest(m, d, k, back=4)[0] for k in ("assets", "net_q", "rev_q", "op_ttm", "rev_ttm", "shares")}
    pf, sf = split_factors(m)
    rows = np.arange(len(m.days))[:, None]
    base = np.take_along_axis(sf, np.clip(s_when, 0, len(sf) - 1), axis=0)
    shares = get["shares"] * np.where(s_when >= 0, sf / base, np.nan)
    cap = lag((m.px * pf).astype(np.float32)) * lag(np.ones(m.shape, np.float32)) * shares
    cap = np.where(cap > 1e7, cap, np.nan)
    # Share count a year ago, brought to today's split basis. The older report may
    # or may not have been restated, so the smaller of both changes is used.
    year_ago = np.vstack([np.ones((252, sf.shape[1])), sf[:-252]])
    raw = get["shares"] / prior["shares"]
    issued = np.log(np.maximum(raw, 1e-3))
    adj = np.log(np.maximum(raw * year_ago / np.where(s_when >= 0, base, np.nan), 1e-3))
    issued = np.where(np.abs(adj) < np.abs(issued), adj, issued)
    issued = np.where(np.abs(issued) < 1.0, issued, np.nan)
    with np.errstate(all="ignore"):
        gross = np.where(np.isfinite(get["gross_ttm"]), get["gross_ttm"], get["rev_ttm"] - get["cogs_ttm"])
        a, e = get["assets"], np.where(get["equity"] > 0, get["equity"], np.nan)
        fresh = np.where((q_when >= 0) & (rows - q_when < 63), 0.5 ** ((rows - q_when) / 40), 0.0)
        growth = get["rev_q"] / prior["rev_q"] - 1
        f = {
            "val_earn": get["net_ttm"] / cap,
            "val_cash": get["cfo_ttm"] / cap,
            "val_fcf": (get["cfo_ttm"] - np.nan_to_num(get["capex_ttm"])) / cap,
            "val_sales": get["rev_ttm"] / cap,
            "val_book": e / cap,
            "q_gross": gross / a,
            "q_roe": get["net_ttm"] / e,
            "q_margin": get["op_ttm"] / get["rev_ttm"],
            "q_margin_chg": get["op_ttm"] / get["rev_ttm"] - prior["op_ttm"] / prior["rev_ttm"],
            "q_accruals": (get["net_ttm"] - get["cfo_ttm"]) / a,
            "g_assets": a / prior["assets"] - 1,
            "g_sales": growth,
            "buyback": np.nan_to_num(get["buyback_ttm"]) / cap,
            "leverage": get["liab"] / a,
            "s_profit": get["net_ttm"] / a,
            "s_cash": get["cfo_ttm"] / a,
            "issuance": issued,
            "surprise": (get["net_q"] - prior["net_q"]) / cap * fresh,
        }
    out = {k: _vs_sector(np.where(np.isfinite(v), v, np.nan), m, ok) for k, v in f.items()}
    out["age"] = company_age(m)
    return out


def company_age(m: Market) -> np.ndarray:
    """Years since the first 8-K report, i.e. roughly since going public."""
    from src.data import sec_events
    ev = sec_events.load()
    first = ev.groupby("symbol")["known_at"].min().reindex(m.ids)
    first = pd.DatetimeIndex(first).tz_localize(None).to_numpy().astype("datetime64[D]")
    days = m.days.values.astype("datetime64[D]")
    age = (days[:, None] - first[None, :]).astype("timedelta64[D]").astype(np.float32) / 365.25
    return np.where(age > 0, np.minimum(age, 8.0), np.nan).astype(np.float32)
