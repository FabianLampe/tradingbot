"""Bitcoin at the hours of the New York exchange, from January 2014 until the first ETF was listed ten years later.

Only the backtest needs these prices: the bot itself follows the ETF. Bitcoin is traded day and night, so the
half-hourly prices of the exchange Bitstamp tell what it cost at the opening auction and at the close.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

import config
from src.data import calendar
from src.data.sec_events import USER_AGENT
from src.storage import db

URL = "https://www.bitstamp.net/api/v2/ohlc/btcusd/"
FILE = config.MACRO_DIR / "bitcoin.parquet"
FIRST, LAST = "2014-01-02", "2024-01-11"          # the last day is the first one of the ETF, there the prices are joined
STEP, MOST = 1800, 1000                           # seconds per price, prices per request


def _fetch(start: int) -> list[dict]:
    r = requests.get(URL, params={"step": STEP, "limit": MOST, "start": start}, headers=USER_AGENT, timeout=60)
    r.raise_for_status()
    return r.json()["data"]["ohlc"]


def at_the_exchange(half_hours: pd.Series, days: pd.DatetimeIndex) -> pd.DataFrame:
    """Price at 09:30 and 16:00 New York time of each day. `half_hours`: price at the beginning of every half hour (UTC)."""
    at = lambda clock: half_hours.reindex((days + pd.Timedelta(clock)).tz_localize(calendar.NY).tz_convert("UTC")).to_numpy()
    return pd.DataFrame({"ao": at("9h30min"), "ac": at("16h")}, index=days)


def build() -> pd.DataFrame:
    a, b = (int(pd.Timestamp(x, tz="UTC").timestamp()) for x in (FIRST, pd.Timestamp(LAST) + pd.Timedelta(days=1)))
    with ThreadPoolExecutor(4) as pool:
        d = pd.DataFrame([x for part in pool.map(_fetch, range(a, b, STEP * MOST)) for x in part]).astype(float)
    price = d.assign(at=pd.to_datetime(d["timestamp"], unit="s", utc=True)).drop_duplicates("at").set_index("at")["open"]
    out = at_the_exchange(price.sort_index(), calendar.trading_days(FIRST, LAST))
    if out.isna().any(axis=None):
        raise RuntimeError(f"Bitcoin-Kurse fehlen für {int(out.isna().any(axis=1).sum())} Tage")
    db.save(out, FILE, index=True)
    return out
