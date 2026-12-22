"""Managers trading the shares of their own company (SEC Form 4).

Directors and officers must report their trades within two business days. What
they buy with their own money on the open market is informative; sales mostly are
not, because people also sell to buy a house or to diversify (Lakonishok/Lee 2001).
Only the filing date counts here: a report is used from the next trading day on.
"""
from __future__ import annotations

import io
import os
import re
import time
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

import config
from src.data.sec_events import CIK_FILE, USER_AGENT

ARCHIVE = config.DATA_DIR / "raw" / "sec_form345"
TABLE = config.DATA_DIR / "news" / "insiders.parquet"
PAGE = "https://www.sec.gov/data-research/sec-markets-data/insider-transactions-data-sets"
COLUMNS = ["cik", "filed", "owner", "role", "code", "shares", "value", "accession_no"]
MIN_VALUE = 10_000            # smaller purchases are symbolic
READ = config.META_DIR / "insiders_read.txt"      # reports already looked at (most contain no trade)


def download() -> int:
    """Fetch the quarterly archives that are not on disk yet."""
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    html = requests.get(PAGE, headers=USER_AGENT, timeout=30).text
    links = sorted(set(re.findall(r'/files/[^"]*?(20(?:1[1-9]|[2-9]\d)q\d)_form345\.zip', html)))
    paths = {q: re.search(rf'/files/[^"]*?{q}_form345\.zip', html).group(0) for q in links}
    n = 0
    for q, p in paths.items():
        target = ARCHIVE / f"{q}_form345.zip"
        if target.exists():
            continue
        r = requests.get("https://www.sec.gov" + p, headers=USER_AGENT, timeout=120)
        r.raise_for_status()
        target.write_bytes(r.content)
        n += 1
        time.sleep(0.2)
    return n


def _role(text: str) -> str:
    t = str(text).lower()
    return "officer" if "officer" in t else "director" if "director" in t else "other"


def _quarter(path: str) -> pd.DataFrame:
    z = zipfile.ZipFile(path)

    def table(name: str, cols: list[str]) -> pd.DataFrame:
        return pd.read_csv(io.BytesIO(z.read(name)), sep="\t", usecols=cols, dtype=str, quoting=3,
                           encoding_errors="replace", on_bad_lines="skip")

    s = table("SUBMISSION.tsv", ["ACCESSION_NUMBER", "FILING_DATE", "DOCUMENT_TYPE", "ISSUERCIK"])
    s = s[s["DOCUMENT_TYPE"] == "4"]
    o = table("REPORTINGOWNER.tsv", ["ACCESSION_NUMBER", "RPTOWNERCIK", "RPTOWNER_RELATIONSHIP"])
    o["role"] = o["RPTOWNER_RELATIONSHIP"].map(_role)
    o = (o.assign(k=o["role"].map({"officer": 0, "director": 1, "other": 2})).sort_values("k")
         .drop_duplicates("ACCESSION_NUMBER"))
    t = table("NONDERIV_TRANS.tsv", ["ACCESSION_NUMBER", "TRANS_CODE", "TRANS_SHARES", "TRANS_PRICEPERSHARE"])
    t = t[t["TRANS_CODE"].isin(["P", "S"])]
    t["shares"] = pd.to_numeric(t["TRANS_SHARES"], errors="coerce")
    t["value"] = t["shares"] * pd.to_numeric(t["TRANS_PRICEPERSHARE"], errors="coerce")
    t = t.groupby(["ACCESSION_NUMBER", "TRANS_CODE"], as_index=False)[["shares", "value"]].sum()
    d = t.merge(s, on="ACCESSION_NUMBER").merge(o, on="ACCESSION_NUMBER")
    return pd.DataFrame({
        "cik": d["ISSUERCIK"].str.lstrip("0").str.zfill(10),
        "filed": pd.to_datetime(d["FILING_DATE"], format="%d-%b-%Y", errors="coerce"),
        "owner": d["RPTOWNERCIK"].str.lstrip("0"), "role": d["role"], "code": d["TRANS_CODE"],
        "shares": d["shares"], "value": d["value"], "accession_no": d["ACCESSION_NUMBER"]})


def build() -> pd.DataFrame:
    files = sorted(str(p) for p in ARCHIVE.glob("*_form345.zip"))
    with ProcessPoolExecutor(8) as pool:
        d = pd.concat(pool.map(_quarter, files), ignore_index=True)
    if TABLE.exists():                      # keep reports fetched live after the last archive
        old = pd.read_parquet(TABLE)
        d = pd.concat([d, old[old["filed"] > d["filed"].max()]], ignore_index=True)
    return save(d)


def save(d: pd.DataFrame) -> pd.DataFrame:
    d = (d.dropna(subset=["filed", "shares"]).drop_duplicates(["accession_no", "code"])
         .sort_values("filed").reset_index(drop=True)[COLUMNS])
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    tmp = TABLE.with_suffix(".tmp")
    d.to_parquet(tmp, index=False, compression="zstd")
    for wait in (0, 1, 3, 10):              # another process may be reading the file
        time.sleep(wait)
        try:
            os.replace(tmp, TABLE)
            return d
        except PermissionError:
            continue
    raise PermissionError(f"{TABLE} is locked by another program")


def load() -> pd.DataFrame:
    return pd.read_parquet(TABLE)


# ------------------------------------------------------------------ live ----

def _daily_index(day: pd.Timestamp, ciks: set[str]) -> list[tuple[str, str]]:
    """(cik, path) of all Form 4 reports of one day that concern our companies."""
    q = (day.month - 1) // 3 + 1
    url = f"https://www.sec.gov/Archives/edgar/daily-index/{day.year}/QTR{q}/form.{day:%Y%m%d}.idx"
    r = requests.get(url, headers=USER_AGENT, timeout=30)
    if r.status_code in (403, 404):         # weekend, holiday or not published yet
        return []
    r.raise_for_status()
    out = []
    for line in r.text.splitlines():
        if line.startswith("4 "):
            m = re.search(r"\s(\d{4,10})\s+(\d{8})\s+(edgar/data/\S+\.txt)", line)
            if m and m.group(1).zfill(10) in ciks:
                out.append((m.group(1).zfill(10), m.group(3)))
    return out


def parse_form4(text: str, accession: str, filed: pd.Timestamp) -> list[dict]:
    """Open-market purchases and sales in one Form 4 (complete submission text)."""
    a, b = text.find("<ownershipDocument>"), text.find("</ownershipDocument>")
    if a < 0 or b < 0:
        return []
    try:
        doc = ET.fromstring(text[a:b + 20])
    except ET.ParseError:
        return []
    get = lambda node, path: (node.findtext(path) or "").strip()
    roles = []
    for o in doc.findall("reportingOwner"):
        rel = o.find("reportingOwnerRelationship")
        flag = lambda k: rel is not None and get(rel, k).lower() in ("1", "true")
        roles.append(("officer" if flag("isOfficer") else "director" if flag("isDirector") else "other",
                      get(o, "reportingOwnerId/rptOwnerCik").lstrip("0")))
    roles.sort(key=lambda r: ["officer", "director", "other"].index(r[0]))
    if not roles:
        return []
    sums: dict[str, list[float]] = {}
    for t in doc.findall("nonDerivativeTable/nonDerivativeTransaction"):
        code = get(t, "transactionCoding/transactionCode")
        if code not in ("P", "S"):
            continue
        num = lambda p: float(get(t, p) or "nan")
        try:
            n, px = (num("transactionAmounts/transactionShares/value"),
                     num("transactionAmounts/transactionPricePerShare/value"))
        except ValueError:
            continue
        s = sums.setdefault(code, [0.0, 0.0])
        s[0] += np.nan_to_num(n)
        s[1] += np.nan_to_num(n * px)
    cik = get(doc, "issuer/issuerCik").lstrip("0").zfill(10)
    return [{"cik": cik, "filed": filed, "owner": roles[0][1], "role": roles[0][0], "code": c,
             "shares": s[0], "value": s[1], "accession_no": accession} for c, s in sums.items()]


def update(until: pd.Timestamp | None = None, max_days: int = 120, log=print) -> int:
    """Fetch all reports filed since the last stored day (below 10 requests per second)."""
    table = load()
    last = table["filed"].max()
    until = pd.Timestamp(until or pd.Timestamp.now()).normalize()
    days = pd.bdate_range(max(last, until - pd.Timedelta(days=max_days)), until)
    ciks = set(pd.read_csv(CIK_FILE, dtype=str)["cik"])
    old = READ.read_text().split() if READ.exists() else []
    seen = set(table["accession_no"]) | set(old)
    added = 0
    for day in days:
        todo = [(c, p) for c, p in _daily_index(day, ciks)]
        todo = {p: c for c, p in todo if Path(p).stem not in seen}
        if not todo:
            continue
        http = requests.Session()
        http.headers.update(USER_AGENT)

        def fetch(p: str) -> list[dict]:
            for wait in (0, 2, 10):
                time.sleep(wait)
                try:
                    r = http.get("https://www.sec.gov/Archives/" + p, timeout=20)
                    if r.status_code == 200:
                        return parse_form4(r.text, Path(p).stem, day)
                except requests.RequestException:
                    pass
            failed.add(Path(p).stem)
            return []

        rows, paths, failed = [], list(todo), set()
        with ThreadPoolExecutor(4) as pool:
            for i in range(0, len(paths), 8):          # 8 requests per second at most
                t0 = time.time()
                for r in pool.map(fetch, paths[i:i + 8]):
                    rows += r
                time.sleep(max(0.0, 1.0 - (time.time() - t0)))
        if rows:
            table = save(pd.concat([table, pd.DataFrame(rows)], ignore_index=True))
            added += len(rows)
        old += [Path(p).stem for p in paths if Path(p).stem not in failed]
        READ.write_text("\n".join(old[-8000:]))
        if log:
            log(f"  Insider {day:%d.%m.%Y}: {len(paths)} neue Meldungen, {len(rows)} Käufe/Verkäufe"
                + (f", {len(failed)} nicht lesbar" if failed else ""))
    return added
