"""The full press releases companies published with their quarterly results (SEC form 8-K, item 2.02).

The event list data/raw/sec8k knows every filing since 2004 and the second it became public, but has the texts only
for 2026. This module fetches the missing ones from the SEC: one request per filing, cut off as soon as the press
release has been read (the pictures behind it are most of the file). It can be stopped at any time and goes on where
it was. While the bot does its daily run it pauses, because the SEC counts the requests of both together.

    python scripts/fetch_press_releases.py

Result: data/raw/press/<year>_<number>.parquet with
  accession_no, cik, known_at (UTC), kind (EX-99.1 ..., 8-K = no attachment, "" = nothing found), text
"""
from __future__ import annotations

import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import pandas as pd
import requests
from lxml import etree, html

import config
from src.data import us_universe
from src.data.fundamentals import USER_AGENT
from src.storage import db

LIST = config.DATA_DIR / "raw" / "sec8k" / "data" / "earnings_8k" / "part-00000.parquet"
DIR = config.DATA_DIR / "raw" / "press"
BOT_LOG = config.JOURNAL_DIR / "bot.log"
YEARS = [*range(2011, 2022), *range(2022, 2026), *range(2004, 2011)]     # prices start at the end of 2011: learning years first
PER_SECOND = 7               # the SEC allows 10
SHARD = 1000
MAX_BYTES = 6_000_000        # of one filing
MAX_TEXT = 80_000            # characters; tables behind that are balance sheets and reconciliations
BLOCK = {"p", "div", "tr", "br", "li", "table", "h1", "h2", "h3", "h4", "h5", "h6", "hr", "title"}

_TYPE = re.compile(rb"<TYPE>([^\r\n<]+)")
_TAGS = re.compile(r"<(?:html|body|p|div|td|font|br)\b", re.I)


def to_text(raw: str) -> str:
    """Readable text of a document; the cells of a table row are separated by |."""
    if _TAGS.search(raw):
        try:
            root = html.fromstring(raw.encode("utf-8"), parser=html.HTMLParser(encoding="utf-8", huge_tree=True))
        except (etree.LxmlError, ValueError):
            return ""
        out: list[str] = []
        for event, e in etree.iterwalk(root, events=("start", "end", "comment", "pi")):
            if event in ("comment", "pi"):
                out.append(e.tail or "")
                continue
            if event == "start":
                if e.tag in BLOCK:
                    out.append("\n")
                if e.tag not in ("script", "style"):
                    out.append(re.sub(r"\s+", " ", e.text or ""))
            else:
                if e.tag in BLOCK:
                    out.append("\n")
                elif e.tag in ("td", "th"):
                    out.append(" | ")
                out.append(re.sub(r"\s+", " ", e.tail or ""))
        raw = "".join(out)
    else:
        raw = re.sub(r"</?[A-Z][A-Z0-9]*>", "", raw)                       # <PAGE>, <TABLE>, <C> of the old text files
    lines = (re.sub(r"(?:\s*\|\s*)+", " | ", re.sub(r"[ \t\xa0]+", " ", x)).strip(" |") for x in raw.splitlines())
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()[:MAX_TEXT]


def pick(filing: bytes) -> tuple[str, str]:
    """(kind, text) of the press release in a complete filing: the first attachment 99, otherwise the form itself."""
    docs = []
    for part in filing.split(b"<DOCUMENT>")[1:]:
        kind = _TYPE.search(part[:400])
        body = part.split(b"<TEXT>", 1)
        if kind and len(body) == 2:
            docs.append((kind.group(1).decode("latin-1").strip().upper(), body[1].split(b"</TEXT>", 1)[0]))
    docs = [d for d in docs if d[0].startswith("EX-99")] + [d for d in docs if d[0].startswith("8-K")]
    for kind, body in docs:
        try:
            raw = body.decode("utf-8")
        except UnicodeDecodeError:
            raw = body.decode("cp1252", errors="replace")
        text = to_text(raw)
        if len(text) > 200:
            return kind, text
    return "", ""


def complete(filing: bytes) -> bool:
    """Is the first attachment 99 there in full? Then nothing behind it is needed."""
    at = filing.find(b"<TYPE>EX-99")
    return at >= 0 and filing.find(b"</DOCUMENT>", at) >= 0


class Pace:
    """At most PER_SECOND requests per second, over all threads."""

    def __init__(self) -> None:
        self.lock, self.next = threading.Lock(), 0.0

    def wait(self) -> None:
        with self.lock:
            at = self.next = max(self.next + 1 / PER_SECOND, time.time())
        time.sleep(max(0.0, at - time.time()))

    def rest(self, seconds: float) -> None:
        with self.lock:
            self.next = max(self.next, time.time() + seconds)


_local = threading.local()


def fetch(cik: str, accession: str, pace: Pace) -> tuple[str, str] | None:
    """The press release of one filing, or None if the SEC could not be reached (it is tried again next time)."""
    if not hasattr(_local, "http"):
        _local.http = requests.Session()
        _local.http.headers.update(USER_AGENT)
    for attempt in range(3):
        pace.wait()
        try:
            with _local.http.get(f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession}.txt",
                                 stream=True, timeout=30) as r:
                if r.status_code == 404:
                    return "", ""
                if r.status_code in (403, 429):                            # too fast: the SEC wants ten quiet minutes
                    pace.rest(630)
                    continue
                r.raise_for_status()
                got = bytearray()
                for chunk in r.iter_content(65536):
                    got += chunk
                    if len(got) > MAX_BYTES or complete(got):
                        break
            return pick(bytes(got))
        except requests.RequestException:
            time.sleep(3 * (attempt + 1))
    return None


def bot_is_loading(now: datetime | None = None) -> bool:
    """Does the log end in the middle of a run? Runs never take longer than 75 minutes, except on Saturdays."""
    if not BOT_LOG.exists():
        return False
    now = now or datetime.now()
    for line in reversed(BOT_LOG.read_text(encoding="utf-8", errors="replace").splitlines()[-300:]):
        m = re.match(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) (?:Morgen|Abend|Wochen)lauf (\S+)", line)
        if m:
            age = (now - datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")).total_seconds()
            return m.group(2) == "gestartet" and age < (5 * 3600 if "Wochenlauf" in line else 75 * 60)
    return False


def wanted() -> pd.DataFrame:
    """All quarterly results of the companies in our register."""
    d = pd.read_parquet(LIST, columns=["cik", "accession_no", "event_date", "knowledge_date"])
    ciks = set(us_universe.registry()["cik"]) - {""}
    d = d[d["cik"].str.zfill(10).isin(ciks)].drop_duplicates("accession_no")
    return d.assign(year=d["knowledge_date"].dt.year).sort_values("knowledge_date").reset_index(drop=True)


def stored() -> set[str]:
    done: set[str] = set()
    for p in DIR.glob("*.parquet"):
        done |= set(pd.read_parquet(p, columns=["accession_no"])["accession_no"])
    return done


def update(years: list[int] | None = None, limit: int | None = None, log=print) -> int:
    DIR.mkdir(parents=True, exist_ok=True)
    todo, done = wanted(), stored()
    todo = todo[~todo["accession_no"].isin(done)]
    todo = pd.concat([todo[todo["year"] == y] for y in years or YEARS])
    todo = todo.head(limit) if limit else todo
    log(f"Pressemitteilungen: {len(done):,} schon da, {len(todo):,} fehlen".replace(",", "."))
    pace, got, t0 = Pace(), 0, time.time()
    with ThreadPoolExecutor(6) as pool:
        for year, group in todo.groupby("year", sort=False):
            for i in range(0, len(group), SHARD):
                rows, failed = [], 0
                part = group.iloc[i:i + SHARD]
                for k in range(0, len(part), 50):
                    while bot_is_loading():
                        time.sleep(30)
                    some = part.iloc[k:k + 50]
                    for c, r in zip(some.itertuples(), pool.map(lambda x: fetch(*x, pace), zip(some["cik"], some["accession_no"]))):
                        if r is None:
                            failed += 1
                        else:
                            rows.append((c.accession_no, c.cik, c.knowledge_date, *r))
                if rows:
                    number = 1 + max((int(p.stem.split("_")[1]) for p in DIR.glob(f"{year}_*.parquet")), default=0)
                    db.save(pd.DataFrame(rows, columns=["accession_no", "cik", "known_at", "kind", "text"]),
                            DIR / f"{year}_{number:03d}.parquet")
                got += len(rows)
                empty = sum(not r[3] for r in rows)
                log(f"{datetime.now():%d.%m. %H:%M} {year}: {i + len(part)}/{len(group)}, {empty} ohne Text, {failed} nicht geladen, "
                    f"{got / (time.time() - t0):.1f} je Sekunde, noch {len(todo) - got}")
                if failed > len(part) / 2:
                    log("Die SEC ist gerade nicht erreichbar. Später einfach neu starten.")
                    return got
    return got
