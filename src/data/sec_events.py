"""Company events from SEC Form 8-K, stamped with the second they became public.

History: ZipLime/sec-8k-events (every 8-K since 2004, open data). Live: the
SEC's own submissions feed. US companies must report material events on this
form, so unlike press headlines the record is complete and never rewritten.

Result: data/news/sec_events.parquet with symbol, known_at (UTC), item, title.
"""
from __future__ import annotations

import glob
import os
import time

import pandas as pd
import requests

import config

RAW = config.DATA_DIR / "raw" / "sec8k" / "data"
EVENTS = config.NEWS_DIR / "sec_events.parquet"
CIK_FILE = config.META_DIR / "cik.csv"
USER_AGENT = {"User-Agent": "tradingbot-research/1.0"}

ITEMS = {
    "1.01": "Wichtiger Vertrag abgeschlossen",
    "1.02": "Wichtiger Vertrag beendet",
    "1.03": "Insolvenz",
    "1.05": "Cyberangriff",
    "2.01": "Kauf/Verkauf eines Unternehmensteils",
    "2.02": "Quartalszahlen",
    "2.03": "Neue Schulden",
    "2.05": "Umbau/Stellenabbau",
    "2.06": "Wertberichtigung",
    "3.01": "Delisting-Hinweis",
    "4.01": "Wechsel des Wirtschaftsprüfers",
    "4.02": "Frühere Bilanz nicht verlässlich",
    "5.02": "Wechsel im Management",
    "5.07": "Hauptversammlung",
    "7.01": "Freiwillige Mitteilung (Reg FD)",
    "8.01": "Sonstiges Ereignis",
}

# SEC numbers of companies without a current ticker; the company itself comes first,
# then its predecessors. "cik@from..to": valid from that day until the day before `to`.
GONE: dict[str, list[str]] = {
    "AAWW": ["1135185"], "ABMD": ["815094"], "ADSW": ["1585790"], "AGN": ["1578845", "884629"], "AHL": ["1267395"], "AIMT": ["1631650"],
    "AJRD": ["40888"], "AKRX": ["3116"], "ALOG": ["6284"], "ALTM": ["1977303@2024-01-04", "1742924"],
    "ALXN": ["899866"], "ARCH": ["1037676"], "ASNA": ["1498301"], "ATGE": ["730464"], "ATH": ["1527469"],
    "ATIP": ["1815849"], "ATVI": ["718877"], "AVB": ["915912"], "AVLR": ["1348036"], "AXGT": ["1636050"],
    "AZPN": ["1897982@2022-05-16", "929940"], "BBBY.OLD": ["886158"], "BGFV": ["1156388"], "BIG": ["768835"],
    "BRKL": ["1049782"], "BTAI": ["1720893"], "CAMP.OLD": ["730255"], "CARA": ["1346830"], "CBAY": ["1042074"],
    "CBPO": ["1369868"], "CCEP": ["1491675"], "CCF": ["830524"], "CCXI.OLD": ["1340652"], "CDMO": ["704562"], "CEQP": ["1136352"],
    "CERN": ["804753"], "CHK": ["895126"], "CHK.OLD": ["895126"], "CIT": ["1171825"], "CLVS": ["1466301"], "CMA": ["28412"],
    "CMO": ["766701"], "CNST": ["1434418"], "COOP": ["933136"], "CORE": ["1318084"], "CRMT": ["799850"],
    "CSFL": ["1102266"], "CTIC": ["891293"], "CTLT": ["1596783"], "CTRA": ["858470"], "CTXS": ["877890"], "CXO": ["1358071"],
    "CY": ["791915"], "CZR.OLD": ["858339"], "DAY": ["1725057"], "DCP": ["1338065"], "DCPH": ["1654151"],
    "DFS": ["1393612"], "DISCK": ["1437107"], "DISH": ["1001082"], "DNR": ["945764"], "DO": ["949039"],
    "DRE": ["783280"], "DS": ["1175483"], "EA": ["712515"], "EBIX": ["814549"],
    "ECOL": ["1783400@2019-11-01", "742126"], "EIGI": ["1237746"], "ELGX": ["1013606"],
    "ENDP": ["1593034", "1100962"], "ENLC": ["1592000", "1209821"], "EPZM": ["1571498"], "EQR": ["906107"], "ESGR": ["1363829"], "ETFC": ["1015780"],
    "EV": ["350797"], "FG.OLD": ["1668428"], "FL": ["850209"], "FLIR": ["354908"], "FLOW": ["1641991"],
    "FOX": ["1754301"], "FPRX": ["1175505"], "FRAN": ["1399935"], "FSCT": ["1145057"], "FTR": ["20520"],
    "FUV": ["1558583"], "GATO": ["1517006"], "GBT": ["1629137"], "GCP": ["1644440"], "GEN.OLD": ["1351051"],
    "GHL": ["1282977"], "GMS": ["1600438"], "GRUB": ["1594109"], "GTT": ["1315255"], "GWPH": ["1351288"],
    "HBI": ["1359841"], "HR": ["1360604@2022-07-20", "899749"], "HCR": ["1549848"], "HDS": ["1573097"], "HES": ["4447"], "HMHC": ["1580156"],
    "HOFV": ["1708176"], "HOLX": ["859737"], "HZNP": ["1492426"], "IAA": ["1745041"], "IBKC": ["933141"],
    "ICON.OLD": ["857737"], "ICPT": ["1270073"], "IGT": ["353944"], "IMMU": ["722830"], "INFO": ["1598014"],
    "IPG": ["51644"], "ITCI": ["1567514"], "JCP": ["1166126"], "JNPR": ["1043604"], "JWN": ["72333"], "K": ["55067"],
    "KEM": ["887730"], "KSU": ["54480"], "LBRDA": ["1611983"], "LCI": ["57725"], "LEG": ["58492"], "LGF-A": ["929351"], "LGTY": ["713425"],
    "LJPC": ["920465"], "LM": ["704051"], "LOGM": ["1420302"], "LSI": ["944314"], "MACK": ["1274792"],
    "MINI": ["911109"], "ML": ["1807846"], "MNK": ["1567892"], "MNTA": ["1235010"], "MR": ["1600470"],
    "MGP": ["1656936"], "MRO": ["101778"], "MTCH": ["891103@2020-07-01", "1575189"], "MSGN": ["1469372"], "MTEM": ["1183765"], "MXIM": ["743316"], "MYOK": ["1552451"],
    "NATI": ["935494"], "NAV": ["808450"], "NE.OLD": ["1458891"], "NBEV": ["1579823"], "NBL": ["72207"], "NEUE": ["1671284"],
    "NWE": ["1993004@2023-10-02", "73088"], "NWS": ["1564708"], "ONDK": ["1420811"], "PACW": ["1102112"], "PBCT": ["1378946"], "PDCO": ["891024"],
    "PFC": ["946647"], "PNM": ["1108426"], "PRMW.OLD": ["1365101"], "PSKY": ["2041610", "813828"], "PSXP": ["1572910"], "PTLA": ["1269021"], "PVAC": ["77159"],
    "PXD": ["1038357"], "QEP": ["1108827"], "QRVO": ["1604778"], "RAD": ["84129"],
    "RCM": ["1910851@2022-06-21", "1472595"], "RDUS": ["912603"], "RDUS.OLD": ["1428522"], "RGLS": ["1505512"],
    "RNAM": ["1599901"], "RP": ["1286225"], "RPT.OLD": ["842183"], "RRD": ["29669"], "SAGE": ["1597553"],
    "SEE": ["1012100"], "SEEL": ["1017491"], "SRCL": ["861878"], "STL": ["1070154"],
    "SUNW": ["1172631"], "SVMK": ["1739936"], "SWN": ["7332"], "TCO": ["890319"], "TEN.OLD": ["1024725"],
    "TERP": ["1599947"], "TGNA": ["39899"], "TIF": ["98246"], "TPIC": ["1455684"], "TRXC": ["876378"],
    "TVTY": ["704415"], "TWTR": ["1418091"], "UA": ["1336917"], "UFS": ["1381531"], "VAR": ["203527"],
    "VBIV": ["764195@2016-05-06", "704159"], "VG.OLD": ["1272830"], "VNTR": ["1705682"], "VSLR": ["1607716"],
    "VTNR": ["890447"], "WBA": ["1618921", "104207"], "WBD": ["1437107"], "WDR": ["1052100"], "WMGI": ["1492658"],
    "WPX": ["1518832"], "WRK": ["1732845", "1636023"], "X": ["1163302"], "XEC": ["1168054"], "XLNX": ["743988"],
    "ZOM": ["1684144"],
}
# Listed companies that got a new SEC number in a merger, a move or a holding reorganisation:
# the numbers under which they reported before. They are added to today's number. An end is
# needed where the old number went on as another company (Alcoa Inc. became Howmet).
BEFORE: dict[str, list[str]] = {
    "AA": ["4281@..2016-11-01"], "AAMI": ["1611702"], "ADEA": ["1690666", "1261694"], "ANGI": ["1491778"],
    "APA": ["6769"], "APO": ["1411494"], "ASH": ["1305014"], "ASRT": ["1005201"], "AVGO": ["1441634", "1649338"],
    "BG": ["1144519"], "BH": ["93859"], "BKR": ["808362"], "BLK": ["1364742"], "CI": ["701221"], "CLB": ["1000229"],
    "CLBK": ["1723596"], "CLMT": ["1340122"], "DBRG": ["1597503"], "DD": ["29915"], "DINO": ["48039"],
    "DIS": ["1001039"], "DK": ["1351541"], "DKNG": ["1772757"], "DMRC": ["1438231"], "DXC": ["23082"],
    "ETN": ["31277"], "EVRG": ["54507"], "FERG": ["1832433"], "FTI": ["1135152"], "FUN": ["811532"],
    "GOOG": ["1288776"], "GOOGL": ["1288776"], "HHH": ["1498828"], "ICE": ["1174746"], "KG": ["1412100"],
    "LBTYA": ["1316631"], "LBTYK": ["1316631"], "LIN": ["884905"], "LOGC": ["1822250"], "MDT": ["64670"],
    "MRVL": ["1058057"], "NAVI": ["1593538"], "NCNO": ["1566895"], "NE": ["1458891"], "NVRI": ["45876"],
    "NWN": ["73020"], "OVV": ["1157806"], "PFSI": ["1568669"], "PNFP": ["1115055"], "PPLI": ["891103@..2020-07-01"],
    "PRG": ["706688"], "PRGO": ["820096"], "PRMB": ["884713"], "QDEL": ["353569"], "RBBN": ["1105472"],
    "SBGI": ["912752"], "SKYD": ["813828"], "SMC": ["1549922"], "STE": ["1624899", "815065"], "STR": ["1703785"],
    "SWX": ["92416"], "TE": ["1844224"], "TKO": ["1091907"], "TPL": ["97517"], "TTGT": ["1293282"],
    "UNIT": ["1620280"], "VNOM": ["1602065"], "VTRS": ["1623613", "69499"], "WCN": ["1057058"], "XERS": ["1346302"],
    "XOM": ["34088"], "XPRO": ["1575828"], "XRX": ["108772"], "Z": ["1334814"], "ZG": ["1334814"], "ZYME": ["1403752"],
}
# Companies whose reports the archive files under a subsidiary (events only, never its accounts).
JOINT: dict[str, list[str]] = {
    "CMS": ["201533"], "EIX": ["92103"], "ES": ["13372@2012-04-10", "23426@2012-04-10"], "ETR": ["7323"],
    "HDS": ["1465264"], "PNM": ["81023"], "QSR": ["1618755"], "TXNM": ["81023"],
}


def _pad(cik) -> str:
    return str(cik).strip().lstrip("0").zfill(10)


def numbers(symbol: str, *tables: dict[str, list[str]]) -> list[tuple[str, str, str]]:
    """(number, valid from, valid to) of all entries for a share; empty dates mean no limit."""
    out = []
    for entry in (e for t in tables for e in t.get(symbol, [])):
        cik, _, span = entry.partition("@")
        start, _, end = span.partition("..")
        out.append((_pad(cik), start, end))
    return out


def in_force(d: pd.DataFrame, when: pd.Series) -> pd.Series:
    """Did the number belong to the share on that day? `d` carries valid_from/valid_to of cik_map()."""
    if when.dt.tz is not None:
        when = when.dt.tz_convert("UTC").dt.tz_localize(None)
    start = pd.to_datetime(d["valid_from"].replace("", "1990-01-01"))
    end = pd.to_datetime(d["valid_to"].replace("", "2200-01-01"))
    return (when >= start) & (when < end)


def current_cik_table() -> dict[str, str]:
    """Ticker -> CIK for listed companies (entity map of the archive)."""
    path = RAW / "entity_map" / "part-00000.parquet"
    if not path.exists():
        return {}
    em = pd.read_parquet(path, columns=["cik", "ticker"]).dropna()
    t = em["ticker"].str.upper().str.replace(".", "-", regex=False)
    return dict(zip(t, em["cik"].map(_pad)))


def official_cik_table() -> dict[str, str]:
    """Ticker -> CIK of everything listed today, foreign companies and funds included."""
    path = config.META_DIR / "names.csv"
    if not path.exists():
        return {}
    d = pd.read_csv(path, dtype=str, keep_default_na=False)
    return dict(zip(d["symbol"], d["cik"].map(_pad))) if "cik" in d else {}


def cik_map(symbols: list[str]) -> pd.DataFrame:
    """All SEC numbers per price series, today's first.

    Columns: symbol, cik, valid_from, valid_to, joint ("1" = subsidiary that reports for its parent).
    Which company a series belongs to is decided in one place only, the registry.
    """
    cur, today = current_cik_table(), official_cik_table()
    path = config.META_DIR / "us_companies.csv"
    if path.exists():
        r = pd.read_csv(path, dtype=str, keep_default_na=False)
        own = {s: _pad(c) for s, c in zip(r["symbol"], r["cik"]) if c}
    else:
        own = cur
    rows = []
    for s in symbols:
        if s not in own:
            continue
        ciks: dict[str, tuple[str, str, str]] = {}
        spans = {c: (a, b) for c, a, b in numbers(s, GONE)}
        if own[s] == cur.get(s) and s in today:        # a brand-new number has no filings in the archive yet
            ciks[today[s]] = (*spans.get(today[s], ("", "")), "")
        ciks.setdefault(own[s], (*spans.get(own[s], ("", "")), ""))
        for joint, more in (("", numbers(s, GONE, BEFORE)), ("1", numbers(s, JOINT))):
            for cik, start, end in more:
                ciks.setdefault(cik, (start, end, joint))
        rows += [{"symbol": s, "cik": c, "valid_from": a, "valid_to": b, "joint": j} for c, (a, b, j) in ciks.items()]
    out = pd.DataFrame(rows, columns=["symbol", "cik", "valid_from", "valid_to", "joint"])
    out.to_csv(CIK_FILE, index=False)
    return out


def build(symbols: list[str], since: str = "2004-01-01") -> pd.DataFrame:
    """Extract all item-level events of the given companies from the archive."""
    ciks = cik_map(symbols)
    wanted = ciks["cik"].unique().tolist()
    parts = []
    for f in sorted(glob.glob(str(RAW / "items" / "*.parquet"))):
        d = pd.read_parquet(f, columns=["cik", "item_code", "knowledge_date", "is_amendment",
                                        "accession_no"],
                            filters=[("cik", "in", wanted)])
        parts.append(d[d["knowledge_date"] >= pd.Timestamp(since, tz="UTC")])
    d = pd.concat(parts, ignore_index=True)
    d = d[~d["is_amendment"].fillna(False).astype(bool)]
    d = d.merge(ciks, on="cik").rename(columns={"item_code": "item", "knowledge_date": "known_at"})
    d = d[in_force(d, d["known_at"])]
    d["title"] = d["item"].map(ITEMS).fillna("")
    d = (d[["symbol", "known_at", "item", "title", "accession_no"]]
         .drop_duplicates(["symbol", "accession_no", "item"])
         .sort_values("known_at").reset_index(drop=True))
    d.to_parquet(EVENTS, index=False, compression="zstd")
    return d


def load() -> pd.DataFrame:
    return pd.read_parquet(EVENTS)


# ------------------------------------------------------------------ live ----

def _filings(http: requests.Session, cik: str, since: pd.Timestamp, pause: float):
    """The SEC's list of a company's filings, page by page; the first page holds the last 1,000."""
    page, older = f"CIK{cik}.json", []
    while page:
        try:
            r = http.get(f"https://data.sec.gov/submissions/{page}", timeout=15)
            r.raise_for_status()
            d = r.json()
            if "filings" in d:
                older = [f["name"] for f in d["filings"]["files"] if f["filingTo"] >= str(since.date())]
                d = d["filings"]["recent"]
            yield d
        except (requests.RequestException, KeyError, ValueError):
            return
        finally:
            time.sleep(pause)
        page = older.pop(0) if older else None


def fetch_recent(symbols: list[str], since: pd.Timestamp, pause: float = 0.12) -> pd.DataFrame:
    """New 8-Ks straight from the SEC (polite: below 10 requests per second)."""
    ciks = pd.read_csv(CIK_FILE, dtype=str) if CIK_FILE.exists() else cik_map(symbols)
    first = ciks[ciks["symbol"].isin(symbols)].drop_duplicates("symbol")
    since = pd.Timestamp(since)
    since = since.tz_localize("UTC") if since.tzinfo is None else since.tz_convert("UTC")
    rows = []
    with requests.Session() as http:
        http.headers.update(USER_AGENT)
        for sym, cik, rec in ((s, c, d) for s, c in zip(first["symbol"], first["cik"]) for d in _filings(http, c, since, pause)):
            for form, items, acc, stamp, doc in zip(rec["form"], rec["items"], rec["accessionNumber"],
                                                    rec["acceptanceDateTime"], rec["primaryDocument"]):
                if form != "8-K":
                    continue
                # The field is labelled UTC but is sometimes Eastern time. Reading
                # it as Eastern can only make an item look *later*, never earlier.
                known = pd.Timestamp(stamp.replace("Z", "")).tz_localize(
                    "America/New_York", ambiguous=True, nonexistent="shift_forward").tz_convert("UTC")
                known = min(known, pd.Timestamp.now(tz="UTC"))
                if known < since:
                    continue
                path = f"{int(cik)}/{acc.replace('-', '')}/{doc}"
                for it in filter(None, str(items).split(",")):
                    rows.append({"symbol": sym, "known_at": known, "item": it.strip(),
                                 "title": ITEMS.get(it.strip(), ""), "accession_no": acc,
                                 "url": f"https://www.sec.gov/Archives/edgar/data/{path}"})
    return pd.DataFrame(rows, columns=["symbol", "known_at", "item", "title", "accession_no", "url"])


def append_live(new: pd.DataFrame) -> pd.DataFrame:
    old = load() if EVENTS.exists() else pd.DataFrame(columns=new.columns)
    cols = ["symbol", "known_at", "item", "title", "accession_no"]
    both = pd.concat([old[cols], new[cols]], ignore_index=True)
    both = both.drop_duplicates(["symbol", "accession_no", "item"], keep="first")
    both = both.sort_values("known_at").reset_index(drop=True)
    tmp = EVENTS.with_suffix(".tmp")
    both.to_parquet(tmp, index=False, compression="zstd")
    os.replace(tmp, EVENTS)
    return both
