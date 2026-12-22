"""Sector and industry of every price series, including delisted companies.

Peers matter twice: news about one company moves its competitors, and the
portfolio must not bet on one sector by accident. The classification follows
Yahoo's scheme; companies that no longer trade are filled in by hand.
"""
from __future__ import annotations

import pandas as pd

import config
from src.data import universe

PROFILE = config.DATA_DIR / "raw" / "defeatbeta" / "data" / "US" / "stock_profile.parquet"
TABLE = config.META_DIR / "companies.csv"

_OIL = ("Energy", "Oil & Gas E&P")
_GENERIC = ("Healthcare", "Drug Manufacturers - Specialty & Generic")
MANUAL: dict[str, tuple[str, str, str]] = {
    "ABMD": ("Abiomed", "Healthcare", "Medical Devices"), "AGN": ("Allergan (Actavis)", *_GENERIC),
    "ALXN": ("Alexion", "Healthcare", "Biotechnology"),
    "ATVI": ("Activision Blizzard", "Communication Services", "Electronic Gaming & Multimedia"),
    "BIG": ("Big Lots", "Consumer Defensive", "Discount Stores"),
    "CERN": ("Cerner", "Healthcare", "Health Information Services"),
    "CHK": ("Chesapeake Energy", *_OIL), "CTLT": ("Catalent", *_GENERIC),
    "CTXS": ("Citrix", "Technology", "Software - Application"), "CXO": ("Concho Resources", *_OIL),
    "DFS": ("Discover Financial", "Financial Services", "Credit Services"),
    "DISCK": ("Discovery (C)", "Communication Services", "Entertainment"),
    "DISH": ("DISH Network", "Communication Services", "Telecom Services"),
    "DNR": ("Denbury", *_OIL), "DO": ("Diamond Offshore", "Energy", "Oil & Gas Drilling"),
    "DRE": ("Duke Realty", "Real Estate", "REIT - Industrial"), "ENDP": ("Endo", *_GENERIC),
    "ETFC": ("E*Trade", "Financial Services", "Capital Markets"),
    "FL": ("Foot Locker", "Consumer Cyclical", "Apparel Retail"),
    "FLIR": ("FLIR Systems", "Technology", "Scientific & Technical Instruments"),
    "FRC": ("First Republic Bank", "Financial Services", "Banks - Regional"),
    "FTR": ("Frontier Communications", "Communication Services", "Telecom Services"),
    "HES": ("Hess", *_OIL), "IGT": ("International Game Technology", "Consumer Cyclical", "Gambling"),
    "INFO": ("IHS Markit", "Industrials", "Consulting Services"),
    "JCP": ("J.C. Penney", "Consumer Cyclical", "Department Stores"),
    "JNPR": ("Juniper Networks", "Technology", "Communication Equipment"),
    "JWN": ("Nordstrom", "Consumer Cyclical", "Department Stores"),
    "KSU": ("Kansas City Southern", "Industrials", "Railroads"),
    "LM": ("Legg Mason", "Financial Services", "Asset Management"), "MNK": ("Mallinckrodt", *_GENERIC),
    "MRO": ("Marathon Oil", *_OIL), "MXIM": ("Maxim Integrated", "Technology", "Semiconductors"),
    "NBL": ("Noble Energy", *_OIL), "PBCT": ("People's United", "Financial Services", "Banks - Regional"),
    "PDCO": ("Patterson Companies", "Healthcare", "Medical Distribution"),
    "PXD": ("Pioneer Natural Resources", *_OIL), "QEP": ("QEP Resources", *_OIL),
    "RRD": ("R.R. Donnelley", "Industrials", "Specialty Business Services"),
    "SRCL": ("Stericycle", "Industrials", "Waste Management"), "SWN": ("Southwestern Energy", *_OIL),
    "TIF": ("Tiffany", "Consumer Cyclical", "Luxury Goods"),
    "TWTR": ("Twitter", "Communication Services", "Internet Content & Information"),
    "VAR": ("Varian Medical", "Healthcare", "Medical Devices"),
    "WBA": ("Walgreens Boots Alliance", "Healthcare", "Pharmaceutical Retailers"),
    "WRK": ("WestRock", "Consumer Cyclical", "Packaging & Containers"),
    "X": ("U.S. Steel", "Basic Materials", "Steel"), "XEC": ("Cimarex Energy", *_OIL),
    "XLNX": ("Xilinx", "Technology", "Semiconductors"),
    "ANSS": ("Ansys", "Technology", "Software - Application"),
    "BBBY": ("Bed Bath & Beyond", "Consumer Cyclical", "Specialty Retail"),
    "FISV": ("Fiserv", "Technology", "Information Technology Services"),
}


def build(ids: list[str]) -> pd.DataFrame:
    prof = pd.read_parquet(PROFILE, columns=["symbol", "sector", "industry"]).drop_duplicates("symbol") \
        .set_index("symbol") if PROFILE.exists() else pd.DataFrame(columns=["sector", "industry"])
    sp = universe.load_sp500()
    name_col = next((c for c in sp.columns if c.lower() in ("name", "security", "company")), None)
    names = dict(zip(sp["symbol"], sp[name_col])) if name_col else {}
    rows = []
    for s in ids:
        if s in MANUAL:
            name, sector, industry = MANUAL[s]
        else:
            name = names.get(s, s)
            sector = prof["sector"].get(s)
            industry = prof["industry"].get(s)
        rows.append({"symbol": s, "name": name, "sector": sector, "industry": industry})
    out = pd.DataFrame(rows)
    out.to_csv(TABLE, index=False)
    return out


def table(ids: list[str] | None = None) -> pd.DataFrame:
    """symbol-indexed frame with name, sector, industry."""
    if TABLE.exists():
        t = pd.read_csv(TABLE, keep_default_na=False).set_index("symbol")
        if ids is None or set(ids) <= set(t.index):
            return t if ids is None else t.loc[ids]
    return build(ids or universe.pit_series("2012-01-01")).fillna("").set_index("symbol")
