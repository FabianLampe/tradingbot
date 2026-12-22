"""Company accounts as they were known on every single day.

Source: the SEC's official XBRL archive (companyfacts). Every number carries the
date it was filed, so a backtest day only sees reports that existed by then,
and companies that later disappeared are included. Later corrections are
ignored on purpose: the first published figure is what the market knew.

Result: data/meta/fundamentals.parquet, one row per company, item and period

  item     e.g. net_q (quarter), net_ttm (last four quarters), assets (balance)
  end      last day of the reporting period
  filed    day of publication (usable on the next trading day)
"""
from __future__ import annotations

import json
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

import config
from src.data import sec_events
from src.storage import db

ZIP = config.DATA_DIR / "raw" / "sec_facts" / "companyfacts.zip"
TABLE = config.META_DIR / "fundamentals.parquet"
API = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
USER_AGENT = {"User-Agent": "tradingbot-research/1.0"}

BALANCE = {
    "assets": ["Assets"],
    "equity": ["StockholdersEquity",
               "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
    "liab": ["Liabilities"],
}
FLOW = {
    "rev": ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet",
            "RevenueFromContractWithCustomerIncludingAssessedTax", "RevenuesNetOfInterestExpense",
            "SalesRevenueGoodsNet"],
    "cogs": ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold"],
    "gross": ["GrossProfit"],
    "net": ["NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic"],
    "op": ["OperatingIncomeLoss"],
    "cfo": ["NetCashProvidedByUsedInOperatingActivities",
            "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"],
    "buyback": ["PaymentsForRepurchaseOfCommonStock"],
}
SHARES = ["WeightedAverageNumberOfDilutedSharesOutstanding", "WeightedAverageNumberOfSharesOutstandingBasic"]


def _facts(node: dict, tags: list[str], unit: str) -> list[dict]:
    """Facts of the first tag that reports a period; companies switch tags over time."""
    seen: dict[tuple, dict] = {}
    for tag in tags:
        for f in node.get(tag, {}).get("units", {}).get(unit, []):
            if not str(f.get("form", "")).startswith(("10-Q", "10-K", "8-K", "20-F", "40-F")):
                continue
            key = (f.get("start"), f["end"])
            old = seen.get(key)
            if old is None or (old["tag"] == tag and f["filed"] < old["filed"]):
                seen[key] = {"start": f.get("start"), "end": f["end"], "val": float(f["val"]),
                             "filed": f["filed"], "tag": tag}
    return list(seen.values())


def _quarters(facts: list[dict]) -> dict[pd.Timestamp, tuple[float, pd.Timestamp]]:
    """Single quarters from quarterly and year-to-date figures: end -> (value, filed)."""
    span = {}
    for f in facts:
        if not f["start"]:
            continue
        s, e = pd.Timestamp(f["start"]), pd.Timestamp(f["end"])
        span[(s, e)] = (f["val"], pd.Timestamp(f["filed"]), (e - s).days)
    out = {e: (v, fd) for (s, e), (v, fd, d) in span.items() if 75 <= d <= 105}
    by_start: dict[pd.Timestamp, list] = {}
    for (s, e), (v, fd, d) in span.items():
        by_start.setdefault(s, []).append((e, v, fd, d))
    for s, rows in by_start.items():
        rows.sort()
        for (e0, v0, f0, d0), (e1, v1, f1, d1) in zip(rows, rows[1:]):
            if 75 <= (e1 - e0).days <= 105 and e1 not in out:
                out[e1] = (v1 - v0, max(f0, f1))
        e, v, fd, d = rows[-1]
        if 345 <= d <= 385 and e not in out:                     # year minus the other three quarters
            inner = [out[q] for q in out if s < q < e - pd.Timedelta(days=60)]
            if len(inner) == 3:
                out[e] = (v - sum(x[0] for x in inner), max(fd, *(x[1] for x in inner)))
    return out


def _ttm(q: dict, facts: list[dict]) -> dict:
    out = {}
    for f in facts:                                               # full fiscal years as reported
        if f["start"]:
            s, e = pd.Timestamp(f["start"]), pd.Timestamp(f["end"])
            if 345 <= (e - s).days <= 385:
                out[e] = (f["val"], pd.Timestamp(f["filed"]))
    ends = sorted(q)
    for i in range(3, len(ends)):
        e = ends[i]
        if e not in out and (e - ends[i - 3]).days <= 300:
            last = [q[x] for x in ends[i - 3:i + 1]]
            out[e] = (sum(x[0] for x in last), max(x[1] for x in last))
    return out


def parse(doc: dict) -> list[tuple]:
    """All items of one company: (item, end, filed, value)."""
    gaap = doc.get("facts", {}).get("us-gaap", {})
    rows: list[tuple] = []
    for item, tags in BALANCE.items():
        rows += [(item, f["end"], f["filed"], f["val"]) for f in _facts(gaap, tags, "USD")]
    for item, tags in FLOW.items():
        facts = _facts(gaap, tags, "USD")
        q = _quarters(facts)
        rows += [(f"{item}_q", e, fd, v) for e, (v, fd) in q.items()]
        rows += [(f"{item}_ttm", e, fd, v) for e, (v, fd) in _ttm(q, facts).items()]
    for f in _facts(gaap, SHARES, "shares"):
        if f["start"] and 75 <= (pd.Timestamp(f["end"]) - pd.Timestamp(f["start"])).days <= 385:
            rows.append(("shares", f["end"], f["filed"], f["val"]))
    return rows


def _parse_part(job: tuple[str, list[str]]) -> list[tuple]:
    path, ciks = job
    out = []
    with zipfile.ZipFile(path) as z:
        names = set(z.namelist())
        for c in ciks:
            name = f"CIK{c}.json"
            if name in names:
                out += [(c, *r) for r in parse(json.loads(z.read(name)))]
    return out


def _finish(rows: list[tuple], ciks: pd.DataFrame) -> pd.DataFrame:
    d = pd.DataFrame(rows, columns=["cik", "item", "end", "filed", "value"])
    d["end"], d["filed"] = pd.to_datetime(d["end"]), pd.to_datetime(d["filed"])
    d = d[(d["filed"] >= d["end"]) & np.isfinite(d["value"])]
    d = d.merge(ciks[["symbol", "cik", "valid_from", "valid_to"]], on="cik")
    d = d[sec_events.in_force(d, d["filed"])]                # never the accounts of a later or earlier owner of the number
    d = d.sort_values(["symbol", "item", "end", "filed"]).drop_duplicates(["symbol", "item", "end"])
    return d[["symbol", "item", "end", "filed", "value"]].reset_index(drop=True)


def build(ciks: pd.DataFrame, workers: int = 10, path: Path = ZIP) -> pd.DataFrame:
    ciks = ciks[ciks["joint"].fillna("") == ""]              # accounts of the parent, not of a subsidiary
    todo = ciks["cik"].unique().tolist()
    jobs = [(str(path), todo[i::workers * 3]) for i in range(workers * 3)]
    with ProcessPoolExecutor(workers) as pool:
        rows = [r for part in pool.map(_parse_part, jobs) for r in part]
    d = _finish(rows, ciks)
    if TABLE.exists():                      # keep what was filed after the archive was made
        old = load()
        d = _first_published(d, old[(old["filed"] > d["filed"].max()) & old["symbol"].isin(ciks["symbol"])])
    db.save(d, TABLE)
    return d


def _first_published(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    both = pd.concat([old, new], ignore_index=True)
    return both.sort_values(["symbol", "item", "end", "filed"]).drop_duplicates(["symbol", "item", "end"])


def load() -> pd.DataFrame:
    return pd.read_parquet(TABLE)


def update(symbols: list[str], ciks: pd.DataFrame, pause: float = 0.15) -> int:
    """Fetch the accounts of companies that have just filed a 10-Q or 10-K."""
    first = ciks[ciks["symbol"].isin(symbols)].drop_duplicates("symbol")
    rows = []
    with requests.Session() as http:
        http.headers.update(USER_AGENT)
        for cik in first["cik"]:
            try:
                r = http.get(API.format(cik=cik), timeout=30)
                r.raise_for_status()
                rows += [(cik, *x) for x in parse(r.json())]
            except (requests.RequestException, ValueError):
                continue
            finally:
                time.sleep(pause)
    if not rows:
        return 0
    old = load()
    both = _first_published(old, _finish(rows, first))
    db.save(both, TABLE)
    return len(both) - len(old)
