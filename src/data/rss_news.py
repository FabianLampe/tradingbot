"""Market-wide headlines from public RSS feeds of whitelisted outlets.

Output schema: title, summary, datetime (UTC, tz-aware), source, link.
"""
from __future__ import annotations

import pandas as pd

FEEDS = {
    "cnbc.com": "https://www.cnbc.com/id/100003114/device/rss/rss.html",
    "marketwatch.com": "https://feeds.content.dowjones.io/public/rss/mw_topstories",
    "finance.yahoo.com": "https://finance.yahoo.com/news/rssindex",
    "federalreserve.gov": "https://www.federalreserve.gov/feeds/press_all.xml",
    "sec.gov": "https://www.sec.gov/news/pressreleases.rss",
}


def fetch_feed(url: str, source: str) -> pd.DataFrame:
    import feedparser
    parsed = feedparser.parse(url, agent="Mozilla/5.0 (research script)")
    rows = []
    for e in parsed.entries:
        ts = e.get("published") or e.get("updated")
        rows.append({
            "title": e.get("title", ""),
            "summary": e.get("summary", ""),
            "datetime": pd.to_datetime(ts, utc=True, errors="coerce"),
            "source": source,
            "link": e.get("link", ""),
        })
    return pd.DataFrame(rows)


def fetch_all_whitelisted() -> pd.DataFrame:
    from config import load_whitelist
    allowed = set(load_whitelist().get("news_outlets", FEEDS.keys()))
    frames = []
    for source, url in FEEDS.items():
        if source not in allowed:
            continue
        try:
            frames.append(fetch_feed(url, source))
        except Exception as e:  # noqa: BLE001
            print(f"  ! RSS {source}: {e}")
    if not frames:
        return pd.DataFrame(columns=["title", "summary", "datetime", "source", "link"])
    df = pd.concat(frames, ignore_index=True).dropna(subset=["datetime"])
    return df.drop_duplicates(subset=["link"])
