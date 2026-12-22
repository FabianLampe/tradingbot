"""Daily OHLCV prices via yfinance, cached as one Parquet file per symbol.

Output schema (index = tz-naive date):
    open, high, low, close, adj_close, volume
"""
from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd
import yfinance as yf
from tqdm.auto import tqdm

from config import DEFAULT_HISTORY_YEARS
from src.storage import db

_COLS = ["open", "high", "low", "close", "adj_close", "volume"]


def _default_start() -> str:
    return (datetime.utcnow() - timedelta(days=365 * DEFAULT_HISTORY_YEARS)).strftime("%Y-%m-%d")


def _normalise(raw: pd.DataFrame) -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame(columns=_COLS)
    if isinstance(raw.columns, pd.MultiIndex):
        raw = raw.droplevel(1, axis=1) if raw.columns.nlevels > 1 else raw
    df = raw.rename(columns=lambda c: str(c).lower().replace(" ", "_"))
    if "adj_close" not in df.columns:
        df["adj_close"] = df["close"]
    df = df[_COLS].dropna(subset=["close"])
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df.index.name = "date"
    return df[~df.index.duplicated(keep="last")].sort_index()


def download_one(symbol: str, start: str | None = None, end: str | None = None) -> pd.DataFrame:
    raw = yf.download(
        symbol, start=start or _default_start(), end=end,
        auto_adjust=False, progress=False, threads=False,
    )
    return _normalise(raw)


def download_and_cache(symbols: list[str], start: str | None = None) -> list[str]:
    """Download and persist. With `start`, new rows are merged into the
    existing file (incremental refresh). Returns symbols cached OK."""
    ok: list[str] = []
    for sym in tqdm(symbols, desc="Prices"):
        try:
            df = download_one(sym, start=start)
            if df.empty:
                continue
            if start is not None and db.price_path(sym).exists():
                old = db.read_prices(sym)
                df = pd.concat([old[old.index < df.index.min()], df])
            db.write_prices(sym, df)
            ok.append(sym)
        except Exception as e:  # noqa: BLE001
            print(f"  ! {sym}: {e}")
    return ok
