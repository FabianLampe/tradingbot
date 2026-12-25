"""Daily OHLCV prices via yfinance, cached as one Parquet file per symbol.

Output schema (index = tz-naive date):
    open, high, low, close, adj_close, volume
"""
from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import yfinance as yf

from config import DATA_DIR, DEFAULT_HISTORY_YEARS, META_DIR
from src.data import calendar
from src.storage import db

logging.getLogger("yfinance").setLevel(logging.CRITICAL)
_COLS = ["open", "high", "low", "close", "adj_close", "volume"]
_PRICE_COLS = ["open", "high", "low", "close"]
RAW_SPLITS = DATA_DIR / "raw" / "defeatbeta" / "data" / "US" / "stock_split_events.parquet"
SPLITS = META_DIR / "splits.parquet"            # the splits of that archive; data/raw is not needed to run the bot
LIVE_SPLITS = META_DIR / "live_splits.csv"      # splits seen after the archive was downloaded


def _default_start() -> str:
    now = datetime.now(timezone.utc)
    return (now - timedelta(days=365 * DEFAULT_HISTORY_YEARS)).strftime("%Y-%m-%d")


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
    df.columns.name = None
    return df[~df.index.duplicated(keep="last")].sort_index()


def download_one(symbol: str, start: str | None = None, end: str | None = None) -> pd.DataFrame:
    raw = yf.download(symbol, start=start or _default_start(), end=end,
                      auto_adjust=False, progress=False, threads=False)
    return _normalise(raw)


def intraday(symbol: str, day: pd.Timestamp) -> pd.DataFrame:
    """Five-minute prices of one trading day in German time, only to look at. Yahoo keeps them for about 60 days."""
    day = pd.Timestamp(day).normalize()
    raw = yf.Ticker(symbol).history(start=day, end=day + pd.Timedelta(days=1), interval="5m", auto_adjust=False, prepost=False)
    if raw is None or raw.empty:
        return pd.DataFrame(columns=_PRICE_COLS)
    d = raw.rename(columns=str.lower)[_PRICE_COLS].dropna()
    d.index = d.index.tz_convert("Europe/Berlin").tz_localize(None)
    return d


def download_batch(symbols: list[str], start: str | None = None, chunk: int = 100, retries: int = 2,
                   splits: list[tuple] | None = None) -> dict[str, pd.DataFrame]:
    """Many symbols at once (about 100 per request batch), with a retry for gaps.

    A trading day that is still running is left out: its "close" is only the last
    price so far. Pass a list as `splits` to collect (symbol, day, ratio).
    """
    out: dict[str, pd.DataFrame] = {}
    final = calendar.last_session()
    todo = list(dict.fromkeys(symbols))
    for attempt in range(retries + 1):
        if not todo:
            break
        if attempt:
            time.sleep(3 * attempt)
        for i in range(0, len(todo), chunk):
            part = todo[i:i + chunk]
            raw = yf.download(part, start=start or _default_start(), auto_adjust=False,
                              progress=False, threads=16, group_by="ticker", actions=splits is not None)
            if raw is None or raw.empty:
                continue
            for s in part:
                try:
                    df = _normalise(raw[s].copy())
                except KeyError:
                    continue
                df = df[df.index <= final]
                if df.empty:
                    continue
                out[s] = df
                if splits is not None and "Stock Splits" in raw[s]:
                    k = raw[s]["Stock Splits"].fillna(0.0)
                    splits += [(s, pd.Timestamp(d).tz_localize(None).normalize(), float(v))
                               for d, v in k[k > 0].items()]
        todo = [s for s in todo if s not in out]
    return out


def merge_history(old: pd.DataFrame, new: pd.DataFrame, fill: bool = False) -> pd.DataFrame | None:
    """Append fresh rows to a stored history.

    Yahoo restates *all* past prices after a split or dividend. The stored rows
    are therefore rescaled to the fresh basis on the first shared day. Without
    that, a 10:1 split would look like a 90 % crash at the seam. Returns None if
    the two pieces do not overlap (then the caller reloads the full history).
    With `fill`, stored days that Yahoo leaves out stay: on 2026-12-23 it had lost all prices of the day before.
    """
    shared = old.index.intersection(new.index)
    if not len(shared):
        return None
    d = shared[0]
    keep = old[~old.index.isin(new.index) if fill else old.index < new.index.min()].copy()
    split = float(new.at[d, "close"] / old.at[d, "close"])
    adj = float(new.at[d, "adj_close"] / old.at[d, "adj_close"])
    if not (np.isfinite(split) and np.isfinite(adj)) or split <= 0 or adj <= 0:
        return None
    if abs(split - 1) > 1e-3:
        keep[_PRICE_COLS] = keep[_PRICE_COLS] * split
        keep["volume"] = keep["volume"] / split
    keep["adj_close"] = keep["adj_close"] * adj
    return pd.concat([keep, new]).sort_index()


def never_shorter(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Result of a full reload without losing history.

    Yahoo sometimes forgets a past: on 2026-12-21 it only knew the last day of MarketAxess.
    Such a piece is appended if it goes on where the stored prices end, otherwise ignored.
    """
    if not len(old) or len(new) >= 0.9 * len(old):
        return new
    both = merge_history(old, new)
    if both is not None:
        return both
    gap = (new.index[0] - old.index[-1]).days
    if 0 < gap <= 10 and abs(np.log(new["close"].iloc[0] / old["close"].iloc[-1])) < 0.25:
        dividend = float(new["adj_close"].iloc[0] / new["close"].iloc[0])
        return pd.concat([old.assign(adj_close=old["adj_close"] * dividend), new])
    return old


def download_and_cache(symbols: list[str], start: str | None = None) -> list[str]:
    """Download and persist. With `start`, new rows are merged into the existing
    history (incremental refresh). Returns the symbols that were cached."""
    ok: list[str] = []
    reload_full: list[str] = []
    splits: list[tuple] = []
    for sym, df in download_batch(symbols, start=start, splits=splits).items():
        if start is not None:
            if not db.price_path(sym).exists():
                reload_full.append(sym)
                continue
            df = merge_history(db.read_prices(sym), df, fill=True)
            if df is None:
                reload_full.append(sym)
                continue
        db.write_prices(sym, df)
        ok.append(sym)
    if reload_full:
        all_time: list[tuple] = []
        for sym, df in download_batch(reload_full, splits=all_time).items():
            if db.price_path(sym).exists():
                df = never_shorter(db.read_prices(sym), df)
            db.write_prices(sym, df)
            ok.append(sym)
        known = archived_splits()
        have, end = set(known["symbol"]), known["report_date"].max()
        splits += [x for x in all_time if x[0] not in have or x[1] > end]
    if start is not None:
        _remember_splits(splits)
    return ok


def import_splits() -> pd.DataFrame:
    """Keep the splits of the archive [symbol, report_date, factor]; factor 10 = ten new shares for one."""
    d = pd.read_parquet(RAW_SPLITS)
    two = d["split_factor"].astype(str).str.split(":", n=1, expand=True)
    k = pd.to_numeric(two[0], errors="coerce") / pd.to_numeric(two[1], errors="coerce")
    d = pd.DataFrame({"symbol": d["symbol"], "report_date": pd.to_datetime(d["report_date"]), "factor": k})
    db.save(d, SPLITS)
    return d


def archived_splits() -> pd.DataFrame:
    if SPLITS.exists():
        return pd.read_parquet(SPLITS)
    if RAW_SPLITS.exists():
        return import_splits()
    # Without them every company with a split would get a wrong market value, and nobody would notice.
    raise FileNotFoundError(f"{SPLITS} fehlt. Bitte den Ordner data/ vollständig kopieren (ohne data/raw).")


def _remember_splits(rows: list[tuple]) -> None:
    """Market values need every split; the archive only knows those before its download."""
    if not rows:
        return
    d = pd.DataFrame(rows, columns=["symbol", "report_date", "split_factor"])
    if LIVE_SPLITS.exists():
        d = pd.concat([pd.read_csv(LIVE_SPLITS, parse_dates=["report_date"], keep_default_na=False), d])
    d.drop_duplicates(["symbol", "report_date"], keep="last").sort_values("report_date").pipe(db.save, LIVE_SPLITS)


def refresh(symbols: list[str], days: int = 40) -> list[str]:
    """Bring stored histories up to date."""
    start = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%d")
    return download_and_cache(symbols, start=start)
