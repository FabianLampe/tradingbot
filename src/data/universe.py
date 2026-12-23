"""Investable universe: S&P 500 constituents and a curated ETF list.

The S&P 500 list is scraped from Wikipedia once and cached in
data/meta/sp500.csv. Symbols are stored in yfinance notation
(BRK.B -> BRK-B).
"""
from __future__ import annotations

from functools import lru_cache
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
TICKERS = META_DIR / "tickers.csv"          # whom a ticker meant from when until when, written by us_universe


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


# Old index tickers that live on under another symbol, with the last day the old
# symbol was in use. Price files are named after today's symbol, so 2018's "FB"
# has to be looked up as META. Several old symbols have since been handed to
# other companies, which is why the date matters.
RENAMED: dict[str, tuple[str, str]] = {
    "ABC": ("COR", "2023-08-29"), "ADS": ("BFH", "2022-04-03"), "ANTM": ("ELV", "2022-06-27"),
    "ARNC": ("HWM", "2020-03-31"), "BBT": ("TFC", "2019-12-06"), "BHGE": ("BKR", "2019-10-17"),
    "BK": ("BNY", "2026-12-31"), "BLL": ("BALL", "2022-05-09"), "CDAY": ("DAY", "2024-01-31"),
    "COG": ("CTRA", "2021-10-01"), "CTL": ("LUMN", "2020-09-17"), "DISCA": ("WBD", "2022-04-08"),
    "DWDP": ("DD", "2019-05-31"), "FB": ("META", "2022-06-08"), "FBHS": ("FBIN", "2022-12-14"),
    "FI": ("FISV", "2025-11-10"), "FLT": ("CPAY", "2024-03-24"), "GPS": ("GAP", "2024-08-21"),
    "HCP": ("DOC", "2019-11-04"), "HFC": ("DINO", "2022-03-14"), "HRS": ("LHX", "2019-06-28"),
    "JEC": ("J", "2019-12-09"), "KORS": ("CPRI", "2018-12-31"), "LB": ("BBWI", "2021-08-02"),
    "MMC": ("MRSH", "2026-12-31"), "MYL": ("VTRS", "2020-11-16"), "NLOK": ("GEN", "2022-11-07"),
    "PEAK": ("DOC", "2024-03-01"), "PKI": ("RVTY", "2023-05-15"), "PX": ("LIN", "2018-10-30"),
    "RE": ("EG", "2023-07-09"), "SATS": ("ECHO", "2026-06-23"), "SYMC": ("GEN", "2019-11-04"), "TMK": ("GL", "2019-08-08"),
    "UTX": ("RTX", "2020-04-02"), "WLTW": ("WTW", "2022-01-09"), "WYND": ("TNL", "2021-02-16"),
    "CBS": ("PSKY", "2019-12-04"), "VIAC": ("PSKY", "2022-02-15"),
    "PARA": ("PSKY", "2025-08-06"), "WPI": ("AGN", "2013-01-23"), "ACT": ("AGN", "2015-06-14"),
}


# Symbols that belonged to one company and were later handed to another one that
# is (or was) in the index too: symbol -> (series of the former owner, last day).
# Yahoo files Dow Chemical's old history under DD (via DowDuPont); the original
# DuPont has no surviving series at all. AGN holds Actavis, which bought the old
# Allergan and took over its symbol.
REUSED: dict[str, tuple[str, str]] = {
    "DOW": ("DD", "2017-08-31"),
    "DD": ("DD-OLD", "2017-08-31"),
    "IR": ("TT", "2020-02-28"),
    "AGN": ("AGN-OLD", "2015-03-16"),
    "LSI": ("LSI-OLD", "2014-05-12"),          # LSI Corp., not Life Storage
    "EP": ("EP-OLD", "2012-05-25"),            # El Paso, not Empire Petroleum
    "RNA": ("RNAM", "2026-02-26"),             # Avidity; its spin-off Atrium inherited the ticker
    "SPCX": ("SPCX-OLD", "2026-06-11"),        # a fund, not SpaceX
}


def renamed(ticker: str) -> str:
    """Today's symbol of an old index ticker."""
    seen = set()
    while ticker in RENAMED and ticker not in seen:
        seen.add(ticker)
        ticker = RENAMED[ticker][0]
    return ticker


def ticker_table() -> dict[str, list[tuple[pd.Timestamp, pd.Timestamp, str]]]:
    """Tickers that did not always mean the same share: ticker -> [(from, until, price series)], first owner first."""
    return _read_tickers(str(TICKERS), TICKERS.stat().st_mtime_ns) if TICKERS.exists() else {}


@lru_cache(maxsize=2)
def _read_tickers(path: str, _version: int) -> dict[str, list[tuple[pd.Timestamp, pd.Timestamp, str]]]:
    d = pd.read_csv(path, dtype=str, keep_default_na=False)
    since, until = (pd.to_datetime(d[c].replace("", far)) for c, far in (("since", "1990-01-01"), ("until", "2200-01-01")))
    since = since.where(since > "2012-01-10", pd.Timestamp("1990-01-01"))         # the archives start in December 2011
    out: dict[str, list] = {}
    for t, s, a, b in zip(d["ticker"], d["symbol"], since - pd.Timedelta(days=10), until):
        out.setdefault(t, []).append((a, b, s))
    return out


def series_id(ticker: str, date=None, grace_days: int = 0) -> str:
    """Name of the price series that belongs to `ticker` as used on `date` (without a date: today's symbol).
    `grace_days` tolerates index lists that adopt a new symbol a few days late."""
    t = _yf(str(ticker))
    if date is None:
        return renamed(t)
    when, grace = pd.Timestamp(date), pd.Timedelta(days=grace_days)
    if t in REUSED and when <= pd.Timestamp(REUSED[t][1]):
        return REUSED[t][0]
    table = ticker_table()
    if t in table:
        last_known = table[t][-1][2] if when > table[t][-1][1] else f"{t}-OLD"
        late = next((s for a, b, s in table[t] if a <= when <= b + grace), last_known)
        return next((s for a, b, s in table[t] if a <= when <= b), late)
    seen = set()
    while t in RENAMED and t not in seen and when <= pd.Timestamp(RENAMED[t][1]) + grace:
        seen.add(t)
        t = RENAMED[t][0]
    return t


def series_ids(ticker: pd.Series, day: pd.Series, wanted: set[str]) -> pd.Series:
    """The same for whole columns: tickers as printed in a source on some day -> price series, NaN if not in `wanted`."""
    ticker = ticker.astype(str).str.upper().str.replace(".", "-", regex=False)
    changed = ticker.isin({*RENAMED, *REUSED, *ticker_table()})               # not always the same share
    pairs = pd.DataFrame({"ticker": ticker[changed], "day": day[changed]})
    who = pairs.drop_duplicates()
    who = who.assign(id=[series_id(s, d) for s, d in zip(who["ticker"], who["day"])])
    out = ticker.copy()
    out[changed] = pairs.merge(who, on=["ticker", "day"], how="left")["id"].to_numpy()
    return out.where(out.isin(wanted))


def members_on(date, members) -> set[str]:
    """Price-series ids of an index member list that was valid on `date`."""
    return {series_id(t, date, grace_days=60) for t in members}


def pit_series(since: str = "2012-01-01") -> list[str]:
    """Price-series ids of every index member since `since`."""
    hist = load_pit_history()
    start = hist[hist["date"] <= since].tail(1)
    rows = pd.concat([start, hist[hist["date"] > since]])
    return sorted(set().union(*(members_on(d, m) for d, m in zip(rows["date"], rows["members"]))))


def membership_mask(dates: pd.DatetimeIndex, tickers: list[str]) -> pd.DataFrame:
    """Boolean date x series frame: was the company an index member that day?
    Members are looked up under the symbol they carried back then."""
    import numpy as np
    hist = load_pit_history()
    pos = hist["date"].searchsorted(dates, side="right") - 1
    cols = {t: i for i, t in enumerate(tickers)}
    arr = np.zeros((len(dates), len(tickers)), dtype=bool)
    cache: dict[int, np.ndarray] = {}
    for r, p in enumerate(pos):
        if p < 0:
            continue
        if p not in cache:
            row = np.zeros(len(tickers), dtype=bool)
            for s in members_on(hist["date"].iloc[p], hist["members"].iloc[p]):
                if s in cols:
                    row[cols[s]] = True
            cache[p] = row
        arr[r] = cache[p]
    return pd.DataFrame(arr, index=dates, columns=tickers)
