"""Reads the figures in the tables of a press release: this quarter and the same quarter a year ago.

The language model only says "profit rose strongly". The tables say by how much, and what became of the cash flow, which
the text often leaves out. Only rules are at work here, so nothing can be guessed or remembered.

In more than half of the stored texts every table cell stands in a line of its own, because press_releases.to_text()
starts a new line for every block inside a cell. rows() puts them together again. to_text() stays as it is on purpose:
the language model has read the learning years in this form. From 2022 on most tables are whole anyway; within the
learning years version 1 was not recognisably better or worse on whole tables (0.062 against 0.088, t = -1.2).

Compared with the accounts filed later (SEC, 2012 to 2021) the change against the year before points the same way for
90 % of the sales, 92 % of the profits and 91 % of the quarterly cash flows. Only half of the releases state a cash flow.
"""
from __future__ import annotations

import re
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

import config
from src import machine
from src.data import press_releases
from src.storage import db

TABLE = config.NEWS_DIR / "press_figures.parquet"
LONGEST = 110                          # characters of a label; anything longer is a sentence

ITEMS = {k: re.compile(p, re.I) for k, p in {
    "sales": r"^(?:consolidated )?(?:total )?(?:net )?(?:operating )?(?:revenues?|sales)(?:,? net)?(?: and other (?:income|revenues?))?(?:\s*\(\w\))?:?$"
             r"|^total (?:net )?(?:operating )?revenues?\b.{0,30}$|^net (?:sales|revenues?)\b.{0,30}$",
    "profit": r"^(?:consolidated )?net (?:income|earnings|loss|\(loss\)|profit)(?:\s*[(/]?\s*(?:loss|income)\s*\)?)?"
              r"(?:,? (?:attributable|available|applicable|allocable) to .{0,60})?(?:\s*\(\w\))?:?$",
    "operating": r"^(?:total )?(?:consolidated )?(?:operating (?:income|profit|loss|earnings|\(loss\))"
                 r"|(?:income|earnings|loss|\(loss\)|profit)(?: ?\(loss\)| ?\(?/? ?loss\)?)? from (?:continuing )?operations)(?: ?\(loss\))?:?$",
    "cash": r"^(?:total )?(?:net )?cash (?:flows? )?(?:\(?(?:used|provided|generated)[^|]{0,30}|from|\(used in\)[^|]{0,20})?"
            r".{0,25}operat(?:ing activities|ions)\b.{0,30}$",
    "per_share": r"^(?:.{0,40}\b)?diluted\b.{0,50}$|^(?:net )?(?:income|earnings|loss|\(loss\))(?: ?\(loss\))? per (?:diluted )?(?:common )?share.{0,40}$",
}.items()}
COLUMNS = ["accession_no", *(f"{k}_{w}" for k in ITEMS for w in ("now", "ago")), "cash_months"]

_CELL = re.compile(r"^\(?\s*-?\$?\s*\(?-?(?:\d{1,3}(?:,\d{3})+|\d+)?(?:\.\d+)?\s*\)?$")
_EMPTY = re.compile(r"^[\s$%)(*†]*$|^\(?[a-z0-9]\)$", re.I)
_ZERO = {"—", "–", "-", "$—", "$ —", "$–", "$-"}
_MONTH = {m: i // 3 for i, m in enumerate(("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"))}
_QUARTER = {"first": 0, "second": 1, "third": 2, "fourth": 3}
_DATE = re.compile(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s*\d{0,2}\s*,?\s*(20[012]\d)?\b"
                   r"|\b(?:q([1-4])\s*[’'`]?\s*(?:fy)?\s*(20[012]\d|[012]\d)|([1-4])q\s*[’'`]?\s*(20[012]\d|[012]\d)"
                   r"|(first|second|third|fourth)\s+quarter[^\d|]{0,12}(20[012]\d)?)\b|\b(20[012]\d)\b", re.I)
_SPAN = re.compile(r"\b(three|six|nine|twelve|3|6|9|12)[ -]+months?\b"
                   r"|\b(thirteen|fourteen|twenty[- ]?(?:six|seven)|thirty[- ]?nine|forty|fifty[- ]?(?:two|three)|13|14|26|27|39|40|52|53)[ -]+weeks?\b"
                   r"|\b(years?)(?:[ -]to[ -]date)?[ -]+ended\b|\b(quarters?)[ -]+ended\b", re.I)
_LENGTH = {"three": 3, "3": 3, "six": 6, "6": 6, "nine": 9, "9": 9, "twelve": 12, "12": 12, "thirteen": 3, "13": 3, "fourteen": 3, "14": 3,
           "26": 6, "27": 6, "39": 9, "40": 9, "forty": 9, "52": 12, "53": 12}


def _number(cell: str) -> float | None:
    s = re.sub(r"[^\d.]", "", cell)
    if s in ("", ".") or s.count(".") > 1:
        return None
    return -float(s) if "(" in cell or cell.startswith("-") else float(s)


def _dates(cell: str) -> list[tuple[int | None, int | None]]:
    """The columns a header announces: (year, quarter), None where it does not say."""
    out = []
    for m in _DATE.finditer(cell):
        month, y1, q1, y2, q2, y3, word, y4, y5 = m.groups()
        q = _MONTH[month.lower()] if month else int(q1 or q2) - 1 if q1 or q2 else _QUARTER[word.lower()] if word else None
        y = y1 or y2 or y3 or y4 or y5
        out.append((int(y) % 100 + 2000 if y else None, q))
    return out


def _months(cell: str) -> int | None:
    """Length of the period a header names last: 3, 6, 9 or 12 months."""
    got = None
    for m in _SPAN.finditer(cell):
        w = (m.group(1) or m.group(2) or "").lower()
        got = 12 if m.group(3) else 3 if m.group(4) else _LENGTH.get(w) or (6 if w.startswith("twenty") else 9 if w.startswith("thirty") else 12)
    return got


def _columns(head: list[tuple[int | None, int | None]], n: int) -> tuple[int, int]:
    """(column of this quarter, column of the same quarter a year ago): the first two, unless the header has exactly one
    date per column and says otherwise. Banks show five quarters in a row, some companies the older year first."""
    if len(head) == n and all(None not in h for h in head):
        before = (head[0][0] - 1, head[0][1])
        if before in head[1:]:
            return 0, head.index(before, 1)
        before = (head[-1][0] - 1, head[-1][1])
        if before in head[:-1] and head[0] < head[-1]:
            return n - 1, head.index(before)
        return 0, 1
    y = [h[0] for h in head if h[0] is not None and h[1] is None]
    if len(y) == n and n in (2, 4) and y[0] == y[1] - 1 and (n == 2 or y[2:] == y[:2]):
        return 1, 0
    return 0, 1


def rows(text: str) -> list[tuple[str, list[float], list, int | None]]:
    """(label, numbers, dates in the header, months) of every table row, whether its cells stand in one line or each in
    its own. A number followed by % is a rate, not a figure, and is left out."""
    out, label, cells, head, fresh, months = [], None, [], [], False, None

    def close() -> None:
        nonlocal head, fresh
        if label and cells and not all(2000 <= v <= 2030 and v == int(v) for v in cells):
            out.append((label, cells[:], head, months))
            fresh = False
            return
        found = _dates(label) + [(int(v), None) for v in cells] if label and (cells or len(label) < 90) else []
        if found:                                   # a header; the first one after a row starts a new table
            head, fresh = (head if fresh else []) + found, True

    for c in (c.strip() for line in text.splitlines() for c in line.split("|")):
        digits = any(h.isdigit() for h in c)
        if not c:
            continue
        if c.startswith(("%", ")%", ") %")):
            if cells:
                cells.pop()
        elif c in _ZERO:
            cells.append(0.0)
        elif c.endswith("%") and len(c) < 12 and digits:
            continue
        elif len(c) < 24 and digits and _CELL.match(c):
            if (v := _number(c)) is not None:
                cells.append(v)
        elif not _EMPTY.match(c):
            close()
            label, cells, months = c, [], _months(c) or months
    close()
    return out


def figures(text: str) -> dict[str, float]:
    """The first row of each item in ITEMS: <item>_now and <item>_ago, and how many months the cash flow covers."""
    got: dict[str, float] = {}
    for label, v, head, months in rows(text):
        if len(v) < 2 or len(label) > LONGEST:
            continue
        for k, pattern in ITEMS.items():
            if f"{k}_now" in got or not pattern.match(label):
                continue
            now, ago = (v[i] for i in _columns(head, len(v)))
            if (abs(now) > 100 or abs(ago) > 100 or now == ago == 0) if k == "per_share" else (abs(now) < 1 and abs(ago) < 1):
                continue
            got[f"{k}_now"], got[f"{k}_ago"] = now, ago
            if k == "cash" and months:
                got["cash_months"] = months
    return got


def _read(job: tuple[str, str, set[str]]) -> pd.DataFrame:
    machine.stay_in_background()
    path, column, wanted = job
    d = pd.read_parquet(path, columns=["accession_no", column], filters=[("accession_no", "in", wanted)])
    return pd.DataFrame([{"accession_no": a, **figures(str(x or "")[:press_releases.MAX_TEXT])} for a, x in zip(d["accession_no"], d[column])], columns=COLUMNS)


def of(wanted: pd.Series, years, workers: int = 6) -> pd.DataFrame:
    """The figures of these releases, in their order. Every text is read once and remembered; the first time takes a
    minute for ten years. A release without a text gets an empty row."""
    known = pd.read_parquet(TABLE) if TABLE.exists() else pd.DataFrame(columns=COLUMNS)
    new = set(wanted) - set(known["accession_no"])
    if new:
        jobs = [(str(p), "text", new) for y in years for p in sorted(press_releases.DIR.glob(f"{y}_*.parquet"))]
        if max(years) >= 2026:                      # these came with the list of events, see reading.texts_of()
            jobs.append((str(press_releases.LIST), "exhibit_text", new))
        with ProcessPoolExecutor(workers) as pool:
            got = pd.concat([d for d in pool.map(_read, jobs) if len(d)] or [known.head(0)]).drop_duplicates("accession_no")
        got = got.set_index("accession_no").reindex(sorted(new)).reset_index()
        known = got if known.empty else pd.concat([known, got], ignore_index=True)
        known[COLUMNS[1:]] = known[COLUMNS[1:]].astype(float)
        db.save(known, TABLE)
    return known.set_index("accession_no").reindex(pd.Index(wanted, name="accession_no")).reset_index()
