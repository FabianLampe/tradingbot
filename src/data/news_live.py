"""Fresh company news without any account or API key.

  Yahoo Finance RSS   the latest ~20 headlines per share with the exact minute
  SEC EDGAR           8-K reports (results, deals, trouble) with the exact second

Everything collected here is stored for good (data/news/live.parquet) and joins the
same archive the model was trained on, so live news takes exactly the same way
through the model as historical news did in the test.
"""
from __future__ import annotations

import re
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit

import pandas as pd
import requests

import config
from src.data import news_archive, sec_events
from src.features.text_encoder import normalise, text_keys
from src.german import number
from src.storage import db

FEED = "https://feeds.finance.yahoo.com/rss/2.0/headline"
LIVE = config.NEWS_DIR / "live.parquet"
AGENT = {"User-Agent": "Mozilla/5.0 (tradingbot-research/1.0)"}
CURRENT = "https://www.sec.gov/cgi-bin/browse-edgar"
DAILY = "https://www.sec.gov/Archives/edgar/daily-index"


def _one_feed(http: requests.Session, symbol: str) -> list[dict] | None:
    for wait in (0, 3, 15):
        time.sleep(wait)
        try:
            r = http.get(FEED, params={"s": symbol, "region": "US", "lang": "en-US"}, timeout=15)
            if r.status_code == 200:
                items = ET.fromstring(r.content).iter("item")
                return [{"symbol": symbol, "title": i.findtext("title") or "", "link": i.findtext("link") or "",
                         "known_at": i.findtext("pubDate")} for i in items]
            if r.status_code == 404:
                return []
        except (requests.RequestException, ET.ParseError):
            continue
    return None


def fetch_yahoo(symbols: list[str], workers: int = 8) -> tuple[pd.DataFrame, list[str]]:
    """Latest headlines per share. Returns (rows, symbols that could not be read)."""
    with requests.Session() as http:
        http.headers.update(AGENT)
        with ThreadPoolExecutor(workers) as pool:
            got = list(pool.map(lambda s: _one_feed(http, s), symbols))
    failed = [s for s, g in zip(symbols, got) if g is None]
    d = pd.DataFrame([r for g in got if g for r in g], columns=["symbol", "title", "link", "known_at"])
    d["known_at"] = pd.to_datetime(d["known_at"], utc=True, errors="coerce", format="mixed")
    d["title"] = d["title"].map(normalise)
    d = d[d["known_at"].notna() & (d["title"].str.len() >= 8)]
    # a clock running ahead at the source must not hide an item from today's decision
    d["known_at"] = d["known_at"].clip(upper=pd.Timestamp.now(tz="UTC"))
    d["publisher"] = d["link"].map(lambda u: urlsplit(u).netloc.removeprefix("www."))
    return d.reset_index(drop=True), failed


def store(rows: pd.DataFrame) -> int:
    """Keep new headlines for good and add them to the news archive."""
    if rows.empty:
        return 0
    d = rows.assign(key=text_keys(rows["title"]), date_only=False, source="live",
                    fetched_at=pd.Timestamp.now(tz="UTC"))
    old = pd.read_parquet(LIVE) if LIVE.exists() else d.iloc[:0]
    d = news_archive.only_new(d, old)
    if d.empty:
        return 0
    cols = news_archive.COLUMNS + ["link", "fetched_at"]
    db.save(pd.concat([old[cols], d[cols]], ignore_index=True) if len(old) else d[cols], LIVE)
    news_archive.append(d[news_archive.COLUMNS])
    return len(d)


def _index_filers(day: pd.Timestamp, forms: tuple[str, ...]) -> set[str]:
    """CIKs that filed one of the forms on a past day."""
    url = f"{DAILY}/{day.year}/QTR{(day.month - 1) // 3 + 1}/form.{day:%Y%m%d}.idx"
    r = requests.get(url, headers=sec_events.USER_AGENT, timeout=30)
    if r.status_code in (403, 404):
        return set()
    r.raise_for_status()
    out = set()
    for line in r.text.splitlines():
        if line.startswith(tuple(f + " " for f in forms)):
            m = re.search(r"\s(\d{4,10})\s+\d{8}\s+edgar/data/", line)
            if m:
                out.add(m.group(1).zfill(10))
    return out


def _current_filers(form: str, since: pd.Timestamp, pages: int = 12) -> set[str]:
    """CIKs in the SEC's list of filings that just came in, back to `since`. This list always exists. No answer
    therefore means that the SEC is out of reach or has blocked us, which must not pass as "nothing new"."""
    out: set[str] = set()
    for p in range(pages):
        for wait in (0, 2, 10):
            time.sleep(wait)
            r = requests.get(CURRENT, headers=sec_events.USER_AGENT, timeout=30,
                             params={"action": "getcurrent", "type": form, "owner": "include", "count": 100,
                                     "start": 100 * p, "output": "atom"})
            if r.status_code == 200:
                break
        if p == 0:
            r.raise_for_status()
        if r.status_code != 200:
            break
        entries = re.findall(r"<title>[^<]*\((\d{10})\)[^<]*</title>.*?<updated>([^<]+)</updated>", r.text, re.S)
        out |= {c for c, stamp in entries if pd.Timestamp(stamp) >= since}
        if len(entries) < 100 or pd.Timestamp(entries[-1][1]) < since:
            break
        time.sleep(0.15)
    return out


def recent_filers(forms: tuple[str, ...], since: pd.Timestamp) -> set[str]:
    """Everybody who filed one of the forms since `since` (up to this minute)."""
    since = pd.Timestamp(since)
    since = since.tz_localize("UTC") if since.tzinfo is None else since
    first = since.tz_convert("America/New_York").tz_localize(None).normalize()
    today = pd.Timestamp.now(tz="America/New_York").tz_localize(None).normalize()
    out: set[str] = set()
    for day in pd.bdate_range(first, today):
        out |= _index_filers(day, forms)
        time.sleep(0.12)
    for f in forms:
        out |= _current_filers(f, since)
    return out


def update_filings(log=print) -> int:
    """New 8-K reports of all companies in the registry since the last stored one."""
    ev = sec_events.load()
    last = ev["known_at"].max()
    ciks = pd.read_csv(sec_events.CIK_FILE, dtype=str, keep_default_na=False).drop_duplicates("symbol")
    todo = ciks.loc[ciks["cik"].isin(recent_filers(("8-K",), last - pd.Timedelta(days=1))), "symbol"].tolist()
    # sent on a Friday evening, shown on Monday: the time in a report can be older than the last one stored
    new = sec_events.fetch_recent(todo, last - pd.Timedelta(days=5))
    n = len(sec_events.append_live(new)) - len(ev) if len(new) else 0
    if log:
        log(f"  SEC-Meldungen: {len(todo)} Firmen geprüft, {n} neue Einträge")
    return n


def update_headlines(symbols: list[str], log=print) -> int:
    rows, failed = fetch_yahoo(symbols)
    n = store(rows)
    if log:
        log(f"  Yahoo-Schlagzeilen: {number(len(rows))} gelesen, {number(n)} neu"
            + (f", {len(failed)} Aktien ohne Antwort" if failed else ""))
    if len(failed) > 0.5 * max(len(symbols), 1):
        raise RuntimeError("Yahoo liefert für mehr als die Hälfte der Aktien keine Nachrichten")
    return n
