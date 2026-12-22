"""Readable company names and SEC numbers of everything listed today (the SEC's own list)."""
from __future__ import annotations

import re

import pandas as pd
import requests

import config
from src.data import us_universe
from src.data.sec_events import USER_AGENT
from src.storage import db

TABLE = config.META_DIR / "names.csv"
URL = "https://www.sec.gov/files/company_tickers.json"
_TAIL = re.compile(r"[\s,/\\]+(?:inc|corp|corporation|co|company|ltd|plc|llc|lp|l\.p|n\.?v|s\.?a|ag|holdings?|hldgs?|group|"
                   r"class [a-c]|cl [a-c]|new|the|de|md|mn|ny|nj|ma|pa|va|wi|oh|fi|can|adr|com)\.?$", re.I)


def tidy(name: str) -> str:
    s = re.sub(r"\s*[/\\][A-Za-z ]{2,}[/\\]?\s*$", "", str(name).strip())
    while True:
        cut = _TAIL.sub("", s).strip(" ,&/\\")
        if cut == s or len(cut) < 2:
            break
        s = cut
    if s.isupper() and len(s) > 4:
        s = " ".join(w if len(w) <= 3 and not re.search("[AEIOUY]", w) else w.capitalize() for w in s.split())
    return s


def update() -> int:
    r = requests.get(URL, headers=USER_AGENT, timeout=30)
    r.raise_for_status()
    d = pd.DataFrame(r.json().values())[["ticker", "title", "cik_str"]]
    d.columns = ["symbol", "name", "cik"]
    d["symbol"] = d["symbol"].str.upper().str.replace(".", "-", regex=False)
    d["cik"] = d["cik"].astype(str).str.zfill(10)
    d = d.drop_duplicates("symbol")
    db.save(d, TABLE)
    return len(d)


def table() -> dict[str, str]:
    """symbol -> name; vanished companies come from the registry of the archives."""
    reg = us_universe.registry()["name"]
    out = {s: tidy(n) for s, n in reg.items() if n}
    if TABLE.exists():
        d = pd.read_csv(TABLE, keep_default_na=False, dtype=str)
        now = dict(zip(d["symbol"], d["name"]))
        out.update({s: tidy(now[s]) for s in reg.index if s in now})
    return out
