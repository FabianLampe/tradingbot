"""Investable universe: S&P 500 constituents and a curated ETF list.

The S&P 500 list is scraped from Wikipedia once and cached in
data/meta/sp500.csv. Symbols are stored in yfinance notation
(BRK.B -> BRK-B).
"""
from __future__ import annotations

from io import StringIO

import pandas as pd
import requests

from config import META_DIR

SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
SP500_CACHE = META_DIR / "sp500.csv"

# Liquid US-listed ETFs: broad market, sectors, factors, bonds, commodities.
ETFS: list[str] = [
    # broad equity
    "SPY", "QQQ", "IWM", "DIA", "VTI", "EFA", "EEM", "VGK", "EWJ", "FXI",
    # sectors
    "XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB", "XLRE",
    "XLC", "SMH", "XBI", "KRE",
    # bonds / rates
    "TLT", "IEF", "SHY", "HYG", "LQD",
    # commodities / other
    "GLD", "SLV", "USO", "DBC",
]

_FALLBACK_SECTOR = "ETF"


def load_sp500(refresh: bool = False) -> pd.DataFrame:
    """Columns: symbol, name, gics_sector, gics_sub_industry."""
    if SP500_CACHE.exists() and not refresh:
        return pd.read_csv(SP500_CACHE)
    html = requests.get(
        SP500_URL, headers={"User-Agent": "Mozilla/5.0 (research script)"}, timeout=30
    ).text
    table = pd.read_html(StringIO(html))[0]
    df = pd.DataFrame({
        "symbol": table["Symbol"].str.replace(".", "-", regex=False),
        "name": table["Security"],
        "gics_sector": table["GICS Sector"],
        "gics_sub_industry": table["GICS Sub-Industry"],
    })
    df.to_csv(SP500_CACHE, index=False)
    return df


def symbols() -> list[str]:
    return load_sp500()["symbol"].tolist()


def etf_symbols() -> list[str]:
    return list(ETFS)


def all_symbols() -> list[str]:
    return sorted(set(symbols()) | set(ETFS))


def by_sector() -> dict[str, list[str]]:
    df = load_sp500()
    return {s: g["symbol"].tolist() for s, g in df.groupby("gics_sector")}


# ---------------------------------------------------------------------------
# Point-in-time membership (avoids survivorship bias in backtests)
# Source: github.com/fja05680/sp500, "S&P 500 Historical Components & Changes
# (Updated).csv" - one row per change date with the full ticker list.
# Stored in data/meta/sp500_hist/components.csv. After its last date the
# current Wikipedia list is used.
# ---------------------------------------------------------------------------

PIT_FILE = META_DIR / "sp500_hist" / "components.csv"


def _yf(t: str) -> str:
    return t.replace(".", "-")


def load_pit_history() -> pd.DataFrame:
    """Columns: date (Timestamp), members (frozenset of yfinance tickers)."""
    df = pd.read_csv(PIT_FILE)
    df["date"] = pd.to_datetime(df["date"])
    df["members"] = df["tickers"].map(lambda s: frozenset(_yf(t) for t in s.split(",")))
    hist = df[["date", "members"]].sort_values("date")
    today = pd.Timestamp.today().normalize()
    if hist["date"].max() < today - pd.Timedelta(days=7):
        hist = pd.concat([hist, pd.DataFrame(
            {"date": [hist["date"].max() + pd.Timedelta(days=1)],
             "members": [frozenset(symbols()) | hist["members"].iloc[-1]]})], ignore_index=True)
    return hist.reset_index(drop=True)


def pit_symbols(since: str = "2021-01-01") -> list[str]:
    """Every ticker that was an S&P 500 member at any time since `since`."""
    hist = load_pit_history()
    start = hist[hist["date"] <= since].tail(1)
    rows = pd.concat([start, hist[hist["date"] > since]])
    return sorted(set().union(*rows["members"]))


def membership_mask(dates: pd.DatetimeIndex, tickers: list[str]) -> pd.DataFrame:
    """Boolean date x ticker frame: was the ticker an index member that day?"""
    hist = load_pit_history()
    pos = hist["date"].searchsorted(dates, side="right") - 1
    cols = {t: i for i, t in enumerate(tickers)}
    import numpy as np
    arr = np.zeros((len(dates), len(tickers)), dtype=bool)
    cache: dict[int, np.ndarray] = {}
    for r, p in enumerate(pos):
        if p < 0:
            continue
        if p not in cache:
            row = np.zeros(len(tickers), dtype=bool)
            for t in hist["members"].iloc[p]:
                if t in cols:
                    row[cols[t]] = True
            cache[p] = row
        arr[r] = cache[p]
    return pd.DataFrame(arr, index=dates, columns=tickers)
