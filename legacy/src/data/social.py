"""Posts from whitelisted subreddits via PRAW. Returns an empty frame when
Reddit credentials are not configured."""
from __future__ import annotations

import os

import pandas as pd

_COLS = ["post_id", "subreddit", "datetime", "title", "summary", "score", "num_comments", "url"]


def fetch_whitelisted(time_filter: str = "day", limit_per_sub: int = 100) -> pd.DataFrame:
    cid, secret = os.getenv("REDDIT_CLIENT_ID"), os.getenv("REDDIT_CLIENT_SECRET")
    if not (cid and secret):
        return pd.DataFrame(columns=_COLS)
    import praw
    from config import load_whitelist
    reddit = praw.Reddit(
        client_id=cid, client_secret=secret,
        user_agent=os.getenv("REDDIT_USER_AGENT", "trading-bot/0.1"),
    )
    rows = []
    for sub in load_whitelist().get("reddit", []):
        try:
            for p in reddit.subreddit(sub).top(time_filter=time_filter, limit=limit_per_sub):
                rows.append({
                    "post_id": p.id, "subreddit": sub,
                    "datetime": pd.to_datetime(p.created_utc, unit="s", utc=True),
                    "title": p.title, "summary": (p.selftext or "")[:2000],
                    "score": p.score, "num_comments": p.num_comments,
                    "url": f"https://reddit.com{p.permalink}",
                })
        except Exception as e:  # noqa: BLE001
            print(f"  ! r/{sub}: {e}")
    return pd.DataFrame(rows, columns=_COLS)
