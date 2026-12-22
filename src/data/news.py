"""Company news from Finnhub (free tier: 60 calls/min).

Output schema: news_id, symbol, datetime (UTC, tz-aware), headline,
summary, source, url. Without FINNHUB_API_KEY every function returns
empty results instead of raising, so the pipeline keeps running.
"""
from __future__ import annotations

import time
from datetime import datetime, timedelta

import pandas as pd
from tqdm.auto import tqdm

from config import FINNHUB_API_KEY

_COLS = ["news_id", "symbol", "datetime", "headline", "summary", "source", "url"]


def _empty() -> pd.DataFrame:
    return pd.DataFrame(columns=_COLS)


def _client():
    import finnhub
    return finnhub.Client(api_key=FINNHUB_API_KEY)


def fetch_company_news(symbol: str, days_back: int = 7, client=None) -> pd.DataFrame:
    if not FINNHUB_API_KEY:
        return _empty()
    client = client or _client()
    to = datetime.utcnow().date()
    frm = to - timedelta(days=days_back)
    items = client.company_news(symbol, _from=frm.isoformat(), to=to.isoformat()) or []
    if not items:
        return _empty()
    df = pd.DataFrame(items)
    df = df.rename(columns={"id": "news_id"})
    df["symbol"] = symbol
    df["datetime"] = pd.to_datetime(df["datetime"], unit="s", utc=True)
    for c in _COLS:
        if c not in df.columns:
            df[c] = None
    return df[_COLS].drop_duplicates(subset=["news_id"])


def fetch_bulk_company_news(symbols: list[str], days_back: int = 7) -> dict[str, pd.DataFrame]:
    if not FINNHUB_API_KEY:
        return {}
    client = _client()
    out: dict[str, pd.DataFrame] = {}
    for sym in tqdm(symbols, desc="Finnhub news"):
        try:
            out[sym] = fetch_company_news(sym, days_back=days_back, client=client)
        except Exception as e:  # noqa: BLE001
            print(f"  ! {sym}: {e}")
            out[sym] = _empty()
        time.sleep(1.05)  # stay under 60 calls/min
    return out
