"""Finds the headlines behind bad news: which of them are about the company itself, and which one explains a sale."""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd

from src.data import calendar, names, news_archive
from src.features import news_features
from src.features.text_encoder import EncodedStore
from src.features.text_rules import PATTERNS
from src.portfolio import hold

DAYS = 10                           # trading days a headline is looked for; the ranking counts events just as long
FRESH = 3                           # the headlines that explain a slump after the results came within these days
MAX_TAGS = 10                       # articles about more companies say little about one of them
BAD = -0.5                          # tone from which on a headline counts as bad
LONG = 150                          # letters of a headline that are quoted
EVENT = {hold.DOWNGRADE: 1 << list(PATTERNS).index("downgrade"), hold.OUTLOOK: 1 << list(PATTERNS).index("guide_down")}
# These first words do not tell which company is meant, the name goes on.
COMMON = {"advanced", "american", "applied", "bank", "best", "first", "general", "global", "great", "home", "international", "live", "national",
          "new", "north", "old", "open", "public", "royal", "s&p", "southern", "standard", "texas", "the", "trade", "united", "west", "western", "york"}
CALLED = {"GOOGL": "google", "GOOG": "google", "META": "facebook"}      # known by another name


def tones(news: pd.DataFrame) -> np.ndarray:
    """Tone of every headline between -1 and 1, NaN if it has not been read yet."""
    store = EncodedStore()
    pos = store.locate(news["key"].to_numpy())
    return np.where(pos >= 0, news_features.headline_tone(news, store, pos), np.nan)


def _plain(text: str) -> str:
    """Names are written in many ways: McDonald's and Mcdonalds, J.C. Penney and JC Penney, Estée and Estee."""
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return " ".join(re.sub(r"[^a-z0-9&]", " ", re.sub(r"['.]", "", text)).split())


def about(title: str, symbol: str, name: str) -> bool:
    """Does a headline name the company? Many are only tagged with it, like reports on a competitor or the whole market."""
    if len(symbol) > 1 and re.search(rf"(?<!\w){re.escape(symbol)}(?!\w)", title):
        return True
    words = _plain(name).split()
    n = next((i for i, w in enumerate(words) if len(w) > 2 and w not in COMMON), len(words) - 1) + 1
    text = f" {_plain(title)} ".replace(" price target ", " ")          # not the retailer Target
    return any(f" {who} " in text for who in (" ".join(words[:n]), CALLED.get(symbol)) if who)


def events(news: pd.DataFrame, ids: Sequence[str], days: int) -> np.ndarray:
    """Downgrades and lowered forecasts per day and company (codes in hold.py). `news`: `t`, `symbol`, `n_tags`, `flags`, `title`.

    The archives tag every third downgrade with other companies as well, often competitors. It only counts
    for a company that the headline names or that is the only one it is tagged with."""
    out, called, col = np.zeros((days, len(ids)), np.uint8), names.table(), {s: j for j, s in enumerate(ids)}
    n = news[(news["flags"].to_numpy(np.int64) & sum(EVENT.values()) > 0) & (news["n_tags"] <= MAX_TAGS) & news["symbol"].isin(col)]
    own = [tags == 1 or about(str(title), s, called.get(s, "")) for title, s, tags in zip(n["title"], n["symbol"], n["n_tags"])]
    n = n[np.array(own, bool)]
    for code, bit in EVENT.items():
        d = n[n["flags"].to_numpy(np.int64) & bit > 0]
        out[d["t"].to_numpy(int), d["symbol"].map(col).to_numpy(int)] |= code
    return out


def behind(news: pd.DataFrame, code: int, symbol: str, name: str = "") -> str:
    """The headline that explains the bad news `code` (see hold.py) best, or nothing. `news`: the headlines of the company
    in the last days with `flags`, `n_tags`, `tone`, `title`, `known_at` and `ago`, the trading days since they came out."""
    news = news.sort_values("known_at", ascending=False)
    own, ago = np.array([about(str(t), symbol, name) for t in news["title"]], bool), news["ago"].to_numpy()
    for bad, bit in EVENT.items():
        hit = (ago == 0) & (news["flags"].to_numpy(np.int64) & bit > 0) & (own | (news["n_tags"].to_numpy() == 1))
        if code & bad and hit.any():
            return _short(news["title"][hit & own if (hit & own).any() else hit].iloc[0])
    sad = news[own & (news["tone"].to_numpy(float) <= BAD) & (ago < (FRESH if code & hold.SLUMP else DAYS))]
    return _short(sad.sort_values("tone", kind="stable")["title"].iloc[0]) if len(sad) else ""


def _short(title: str) -> str:
    title = " ".join(str(title).split())
    return title if len(title) <= LONG else title[:LONG].rsplit(" ", 1)[0] + " …"


# ---------------------------------------------------------- earlier years ----

def _archive(days: pd.DatetimeIndex, keep: Callable[[pd.DataFrame], np.ndarray]) -> pd.DataFrame:
    """Headlines of all years about few companies, with the row `t` of the day on which they were known."""
    n = news_archive.load(["key", "symbol", "known_at", "date_only", "n_tags", "flags"])
    n = n[(n["n_tags"] <= MAX_TAGS) & keep(n)]
    day = calendar.decision_day(n["known_at"], n["date_only"], days)
    return n[day.notna().to_numpy()].assign(t=days.get_indexer(day.dropna()))


def _with_titles(n: pd.DataFrame) -> pd.DataFrame:
    return n.assign(title=news_archive.load(["title"])["title"].loc[n.index])


def events_of_the_past(days: pd.DatetimeIndex, ids: Sequence[str]) -> np.ndarray:
    """events() for every day."""
    return events(_with_titles(_archive(days, lambda n: n["flags"].to_numpy(np.int64) & sum(EVENT.values()) > 0)), ids, len(days))


def of_the_past(days: pd.DatetimeIndex, sales: pd.DataFrame) -> list[str]:
    """behind() for sales of earlier years: `symbol`, `t` (row of the day in `days`) and `code`."""
    if sales.empty:
        return []
    n = _archive(days, lambda n: n["symbol"].isin(sales["symbol"]).to_numpy())
    company = dict(tuple(n.groupby("symbol")))
    rows = [d[(d["t"] <= s.t) & (d["t"] > s.t - DAYS)] for s in sales.itertuples() for d in [company.get(s.symbol, n.iloc[:0])]]
    need = pd.concat(rows)
    need = _with_titles(need[~need.index.duplicated()])
    need["tone"] = tones(need)
    called = names.table()
    return [behind(need.loc[r.index].assign(ago=s.t - r["t"]), int(s.code), s.symbol, called.get(s.symbol, "")) for r, s in zip(rows, sales.itertuples())]
