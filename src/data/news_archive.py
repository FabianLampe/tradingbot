"""One clean table of company news from several open archives.

Sources (see scripts/build_history.py for the downloads)

  fnspid   Nasdaq/Benzinga/Zacks headlines 2009-2023   (date only)
  yahoo    Yahoo Finance headlines since 03/2025       (date only)
  dojo     Nasdaq.com headlines since 2025 with every tagged ticker
  live     what the bot itself collected (src/data/news_live.py)

Result: data/news/archive.parquet, one row per (article, company)

  key        hash of the headline, joins to the encoded texts
  symbol     price-series id (old tickers are mapped to today's symbol)
  known_at   when it became public (UTC)
  date_only  True if the source only gives a calendar date
  n_tags     how many companies the same article is about
  flags      recognised events, one bit per rule (src/features/text_rules.py)
"""
from __future__ import annotations

import os
import re

import numpy as np
import pandas as pd

import config
from src.data import universe, us_universe
from src.features.text_encoder import normalise, text_keys
from src.features.text_rules import rule_bits

RAW = config.DATA_DIR / "raw"
ARCHIVE = config.NEWS_DIR / "archive.parquet"
COLUMNS = ["key", "symbol", "known_at", "date_only", "title", "publisher", "source"]


def _map_symbols(sym: pd.Series, dates: pd.Series, wanted: set[str]) -> pd.Series:
    """Ticker as printed in the source -> price-series id (NaN if unknown)."""
    sym = sym.astype(str).str.upper().str.replace(".", "-", regex=False)
    out = sym.where(sym.isin(wanted))
    for old, (_, last_day) in universe.RENAMED.items():
        hit = (sym == old) & (dates <= pd.Timestamp(last_day))
        if hit.any():
            out[hit] = universe.series_id(old)
        # after the hand-over the old ticker belongs to somebody else
        out[(sym == old) & (dates > pd.Timestamp(last_day))] = np.nan
    for old, (owner, last_day) in universe.REUSED.items():
        out[(sym == old) & (dates <= pd.Timestamp(last_day))] = owner
    return out.where(out.isin(wanted))


def _finish(df: pd.DataFrame, source: str, wanted: set[str]) -> pd.DataFrame:
    df = df.dropna(subset=["title", "stamp"]).copy()
    df["symbol"] = _map_symbols(df["symbol"], df["stamp"].dt.normalize(), wanted)
    df = df.dropna(subset=["symbol"])
    df["title"] = df["title"].map(normalise)
    df = df[df["title"].str.len() >= 8]
    df["known_at"] = df["stamp"].dt.tz_localize("UTC")
    df["source"] = source
    df["publisher"] = df["publisher"].fillna("").astype(str)
    df["key"] = text_keys(df["title"])
    return df[COLUMNS]


def load_fnspid(wanted: set[str]) -> pd.DataFrame:
    frames = []
    for name in ("headlines_sp500.parquet", "headlines_nasdaq_sp500.parquet",
                 "headlines_wide.parquet", "headlines_nasdaq_wide.parquet"):
        path = RAW / "fnspid" / name
        if not path.exists():
            continue
        d = pd.read_parquet(path)
        d.columns = ["stamp", "title", "symbol", "publisher"]
        d["stamp"] = pd.to_datetime(d["stamp"].str.replace(" UTC", "", regex=False), errors="coerce")
        d = d[(d["stamp"] >= "2009-01-01") & (d["stamp"] < "2024-01-01")]
        # The few clock times in this source are unreliable: use the date only.
        d["stamp"] = d["stamp"].dt.normalize()
        d["date_only"] = True
        frames.append(_finish(d, "fnspid", wanted))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COLUMNS)


def load_yahoo(wanted: set[str]) -> pd.DataFrame:
    path = RAW / "defeatbeta" / "stock_news_headlines.parquet"
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    d = pd.read_parquet(path, columns=["symbol", "title", "publisher", "report_date"])
    d["stamp"] = pd.to_datetime(d["report_date"], errors="coerce")
    d["date_only"] = True
    return _finish(d, "yahoo", wanted)


def load_dojo(wanted: set[str]) -> pd.DataFrame:
    path = RAW / "dojo" / "data.parquet"
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    d = pd.read_parquet(path, columns=["title", "publish_date", "publisher", "on_symbol_json", "url"])
    d = d[d["on_symbol_json"].fillna("").str.len() > 5].drop_duplicates("url")
    tag = re.compile(r'"symbol":\s*"([^"|]+)')
    d["symbol"] = d["on_symbol_json"].map(lambda s: sorted({x.upper() for x in tag.findall(s)}))
    d = d.explode("symbol").dropna(subset=["symbol"])
    d["stamp"] = pd.to_datetime(d["publish_date"], errors="coerce", format="mixed", utc=True) \
        .dt.tz_localize(None).dt.normalize()
    d["date_only"] = True
    return _finish(d, "dojo", wanted)


def load_live(wanted: set[str]) -> pd.DataFrame:
    path = config.NEWS_DIR / "live.parquet"
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    d = pd.read_parquet(path)
    return d.loc[d["symbol"].isin(wanted), COLUMNS]


def build(wanted: list[str] | None = None) -> pd.DataFrame:
    """Merge all sources, drop repeats, count how many companies each article tags."""
    wanted_set = set(wanted or us_universe.registry().query("cik != ''").index) | set(universe.etf_symbols())
    parts = [f(wanted_set) for f in (load_fnspid, load_yahoo, load_dojo, load_live)]
    df = pd.concat([p for p in parts if len(p)], ignore_index=True)
    df["known_at"] = pd.to_datetime(df["known_at"], utc=True)
    day = df["known_at"].dt.floor("D")
    df = df.assign(_day=day).sort_values(["known_at", "date_only"])
    df = df.drop_duplicates(["key", "symbol", "_day"], keep="first")
    df["n_tags"] = df.groupby(["key", "_day"])["symbol"].transform("nunique").astype(np.int16)
    # The same headline about the same company again within 5 days is no news.
    df = df.sort_values(["symbol", "key", "known_at"])
    gap = df.groupby(["symbol", "key"], sort=False)["known_at"].diff()
    df = df[gap.isna() | (gap > pd.Timedelta(days=5))]
    df = df.drop(columns="_day").sort_values("known_at").reset_index(drop=True)
    df["flags"] = rule_bits(df["title"])
    df.to_parquet(ARCHIVE, index=False, compression="zstd")
    return df


def append(rows: pd.DataFrame) -> int:
    """Add freshly collected headlines without rebuilding the whole archive."""
    old = load()
    d = rows[COLUMNS].copy()
    d["known_at"] = pd.to_datetime(d["known_at"], utc=True).astype(old["known_at"].dtype)
    d["n_tags"] = d.groupby("key")["symbol"].transform("nunique").astype(np.int16)
    # The same headline about the same company again within 5 days is no news.
    near = old[old["known_at"] >= d["known_at"].min() - pd.Timedelta(days=5)]
    seen = near.groupby(["symbol", "key"])["known_at"].max()
    last = pd.MultiIndex.from_frame(d[["symbol", "key"]]).map(seen.to_dict())
    gap = d["known_at"].reset_index(drop=True) - pd.Series(pd.to_datetime(list(last), utc=True))
    d = d[(gap.isna() | (gap > pd.Timedelta(days=5))).to_numpy()]
    if d.empty:
        return 0
    d["flags"] = rule_bits(d["title"])
    both = pd.concat([old, d[old.columns]], ignore_index=True).sort_values("known_at", kind="stable")
    tmp = ARCHIVE.with_suffix(".tmp")
    both.to_parquet(tmp, index=False, compression="zstd")
    os.replace(tmp, ARCHIVE)
    return len(d)


def reflag() -> int:
    """Apply changed keyword rules to the stored headlines. Returns the number of changes."""
    d = load()
    new = rule_bits(d["title"])
    changed = int((new != d["flags"].to_numpy()).sum())
    d["flags"] = new
    tmp = ARCHIVE.with_suffix(".tmp")
    d.to_parquet(tmp, index=False, compression="zstd")
    os.replace(tmp, ARCHIVE)
    return changed


def load() -> pd.DataFrame:
    if not ARCHIVE.exists():
        return build()
    return pd.read_parquet(ARCHIVE)
