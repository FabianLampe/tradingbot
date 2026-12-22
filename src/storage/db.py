"""Parquet-backed storage helpers.

We use Parquet (one file per ticker) rather than SQLite/Postgres because:
  - Columnar => fast aggregations across tickers.
  - Good compression (5–10x vs CSV).
  - Native pandas + pyarrow support, no daemon to run.
  - Trivial to ship to the GPU server (just rsync the directory).

For news we use one file per ticker per year to keep partitions small.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import pandas as pd

from config import NEWS_DIR, PRICES_DIR


# ---------- safe writing ----------

def swap(tmp: Path, path: Path) -> None:
    """Put a finished file in the place of the old one. Whoever reads finds a complete file at any time, even after
    a power cut. Windows refuses while the dashboard is reading the old one, so it is tried a few times."""
    for wait in (0, 0.2, 1, 3, 10):
        time.sleep(wait)
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            continue
    raise PermissionError(f"{path} is locked by another program")


def save(d: pd.DataFrame, path: Path, index: bool = False, compression: str = "zstd") -> None:
    tmp = path.with_name(path.name + ".tmp")
    if path.suffix == ".csv":
        d.to_csv(tmp, index=index)
    else:
        d.to_parquet(tmp, index=index, compression=compression)
    swap(tmp, path)


def save_text(text: str, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    swap(tmp, path)


# ---------- prices ----------

# Yahoo puts two companies into one series when a ticker changes hands: SPCX was a fund
# before SpaceX, PARA was Paramount. Prices before this day belong to somebody else.
SINCE = {"DLPH": "2017-12-05", "MTCH": "2015-11-19", "PARA": "2021-02-12", "RNA": "2026-02-27", "SPCX": "2026-06-12"}


def price_path(symbol: str) -> Path:
    return PRICES_DIR / f"{symbol}.parquet"


def write_prices(symbol: str, df: pd.DataFrame) -> Path:
    """Persist OHLCV history for a symbol. Overwrites existing file."""
    path = price_path(symbol)
    save(df, path, index=True, compression="snappy")
    return path


def read_prices(symbol: str) -> pd.DataFrame:
    path = price_path(symbol)
    if not path.exists():
        raise FileNotFoundError(f"No price data for {symbol} at {path}")
    df = pd.read_parquet(path)
    return df[df.index >= SINCE[symbol]] if symbol in SINCE else df


def read_all_prices(symbols: list[str] | None = None) -> dict[str, pd.DataFrame]:
    """Load every cached symbol (or a subset) into a dict."""
    if symbols is None:
        symbols = [p.stem for p in PRICES_DIR.glob("*.parquet")]
    return {s: read_prices(s) for s in symbols if price_path(s).exists()}


# ---------- news ----------

def news_path(symbol: str, year: int) -> Path:
    return NEWS_DIR / f"{symbol}_{year}.parquet"


def write_news(symbol: str, year: int, df: pd.DataFrame) -> Path:
    path = news_path(symbol, year)
    df.to_parquet(path, index=False)
    return path


def read_news(symbol: str, year: int | None = None) -> pd.DataFrame:
    """Read news for a symbol. If year is None, concatenate all cached years."""
    if year is not None:
        return pd.read_parquet(news_path(symbol, year))
    files = sorted(NEWS_DIR.glob(f"{symbol}_*.parquet"))
    if not files:
        raise FileNotFoundError(f"No news cached for {symbol}")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
