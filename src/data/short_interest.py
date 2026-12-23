"""How many shares of every company are sold short: free reports of the US supervisor FINRA.

Brokers report their short positions twice a month, as of the 15th and of the last trading day. FINRA publishes
the totals seven trading days later. The bot uses a report from the ninth trading day on, in the backtest as in
production. Reports older than December 2017 are not available.
"""
from __future__ import annotations

import io
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

import config
from src.data import calendar
from src.data.sec_events import USER_AGENT
from src.german import number
from src.storage import db

URL = "https://cdn.finra.org/equity/otcmarket/biweekly/shrt{:%Y%m%d}.csv"
FILE = config.META_DIR / "short_interest.parquet"
FIRST = pd.Timestamp("2017-12-29")
DELAY = 9                                       # trading days from the settlement day to the first decision that uses it
COLUMNS = {"symbolCode": "symbol", "currentShortPositionQuantity": "short", "previousShortPositionQuantity": "before",
           "averageDailyVolumeQuantity": "volume"}


def settlement_days(first, last) -> list[pd.Timestamp]:
    """The 15th (or the trading day before) and the last trading day of every month in [first, last]."""
    out = []
    for p in pd.period_range(first, last, freq="M"):
        d = calendar.trading_days(p.start_time, p.end_time.normalize())
        out += [d[d.day <= 15][-1], d[-1]]
    return [d for d in out if pd.Timestamp(first) <= d <= pd.Timestamp(last)]


def usable_from(day) -> pd.Timestamp:
    """The first trading day whose decision may use the report of this settlement day."""
    day = pd.Timestamp(day)
    return calendar.trading_days(day, day + pd.Timedelta(days=30))[DELAY]


def parse(text: str) -> pd.DataFrame:
    """Shares sold short now and at the report before, and the usual volume per day. Since September 2026 every value
    is in quotation marks; before that a single one could be part of a name."""
    d = pd.read_csv(io.StringIO(text), sep="|", dtype=str, keep_default_na=False, quoting=0 if text.startswith('"') else 3)
    d = d[~d["marketClassCode"].isin(["OTC", "OTCBB"])].rename(columns=COLUMNS)[list(COLUMNS.values())]
    return d.astype({"short": "int64", "before": "int64", "volume": "int64"}).drop_duplicates("symbol")


def download(day: pd.Timestamp) -> pd.DataFrame:
    r = requests.get(URL.format(day), headers=USER_AGENT, timeout=60)
    r.raise_for_status()
    d = parse(r.content.decode("latin-1"))
    if len(d) < 5000:                            # usually more than 8,000 companies and funds
        raise ValueError(f"Bericht vom {day:%d.%m.%Y} ist unvollständig ({len(d)} Zeilen)")
    return d.assign(day=day)


def load() -> pd.DataFrame:
    """All reports [symbol, short, before, volume, day]; empty if there are none yet."""
    if not FILE.exists():
        return pd.DataFrame({"symbol": pd.Series(dtype=str), "short": pd.Series(dtype="int64"), "before": pd.Series(dtype="int64"),
                             "volume": pd.Series(dtype="int64"), "day": pd.Series(dtype="datetime64[us]")})
    return pd.read_parquet(FILE)


def update(log=print) -> None:
    """Fetch every report that the next decision may use and that is not stored yet."""
    old = load()
    due = [d for d in settlement_days(FIRST, calendar.next_open()) if usable_from(d) <= calendar.next_open()]
    todo = sorted(set(due) - set(old["day"].unique()))
    if todo:
        with ThreadPoolExecutor(4) as pool:
            new = list(pool.map(download, todo))
        db.save(pd.concat([old, *new], ignore_index=True), FILE)
    log(f"  Leerverkäufe: Bericht vom {due[-1]:%d.%m.%Y}, {number(len(todo))} neu geladen")
