"""Macro panel: FRED if FRED_API_KEY is set, otherwise a market-based proxy
panel from yfinance (VIX, rates, dollar, oil, gold) so the pipeline still
works without a key.

All series are forward-filled to business days. Columns are prefixed with
`m_` so they never collide with per-stock features.
"""
from __future__ import annotations

import pandas as pd

from config import FRED_API_KEY

FRED_SERIES = {
    "VIXCLS": "m_vix",
    "DGS10": "m_us10y",
    "DGS2": "m_us2y",
    "T10Y2Y": "m_curve_10y2y",
    "DFF": "m_fed_funds",
    "BAMLH0A0HYM2": "m_hy_spread",
    "DTWEXBGS": "m_usd_index",
    "DCOILWTICO": "m_wti",
    "DTB3": "m_us3m",            # money-market rate, needed for the interest on credit and shorts
    "DEXUSEU": "m_eurusd",
}

YF_PROXIES = {
    "^VIX": "m_vix",
    "^TNX": "m_us10y",
    "^IRX": "m_us3m",
    "DX-Y.NYB": "m_usd_index",
    "CL=F": "m_wti",
    "GC=F": "m_gold",
    "EURUSD=X": "m_eurusd",
}


def fetch_series(series_id: str, start: str = "2005-01-01") -> pd.Series:
    if not FRED_API_KEY:
        raise RuntimeError("FRED_API_KEY not set")
    from fredapi import Fred
    s = Fred(api_key=FRED_API_KEY).get_series(series_id, observation_start=start)
    s.index = pd.to_datetime(s.index)
    return s.rename(series_id)


def _fred_panel(start: str) -> pd.DataFrame:
    cols = {}
    for sid, name in FRED_SERIES.items():
        try:
            cols[name] = fetch_series(sid, start=start)
        except Exception as e:  # noqa: BLE001
            print(f"  ! FRED {sid}: {e}")
    return pd.DataFrame(cols)


def _yf_panel(start: str) -> pd.DataFrame:
    import yfinance as yf
    cols = {}
    for tic, name in YF_PROXIES.items():
        try:
            raw = yf.download(tic, start=start, auto_adjust=True, progress=False, threads=False)
            close = raw["Close"]
            if isinstance(close, pd.DataFrame):
                close = close.iloc[:, 0]
            close.index = pd.to_datetime(close.index).tz_localize(None).normalize()
            cols[name] = close
        except Exception as e:  # noqa: BLE001
            print(f"  ! yfinance {tic}: {e}")
    return pd.DataFrame(cols)


def fetch_panel(start: str = "2005-01-01") -> pd.DataFrame:
    df = _fred_panel(start) if FRED_API_KEY else _yf_panel(start)
    if df.empty:
        return df
    df = df.sort_index()
    bdays = pd.bdate_range(df.index.min(), df.index.max())
    df = df.reindex(df.index.union(bdays)).ffill().reindex(bdays)
    # derived changes are more stationary than levels
    for c in list(df.columns):
        df[f"{c}_chg5"] = df[c].diff(5)
    df.index.name = "date"
    return df
