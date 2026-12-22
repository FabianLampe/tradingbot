"""Price histories of companies that have left the index or the exchange.

Yahoo drops delisted companies and hands their tickers to newcomers. A backtest
that only knows today's listings therefore tests on survivors, which flatters
every result. This module fills the gap from two open archives:

  beta    defeatbeta/yahoo-finance-data (Yahoo history, incl. 2025/26 delistings)
  fnspid  FNSPID price files (Yahoo history as of 2020/2023)

A file is accepted only if it already covers the company's time as an index
member; a series that starts years later belongs to a different company that
inherited the ticker.
"""
from __future__ import annotations

import io
import zipfile

import numpy as np
import pandas as pd

import config
from src.data import universe
from src.storage import db

RAW = config.DATA_DIR / "raw"
FNSPID_ZIP = RAW / "fnspid_prices" / "Stock_price" / "full_history.zip"
BETA_DIR = RAW / "defeatbeta" / "data" / "US"
REGISTRY = config.META_DIR / "delisted.csv"

# Same ticker and overlapping dates, but verified to be another company:
# Life Storage instead of LSI Corp., Overstock instead of Bed Bath, Empire Petroleum instead of El Paso.
WRONG_COMPANY = {"fnspid:LSI", "beta:BBBY", "beta:EP"}
FNSPID_JOINTS = pd.to_datetime(["2015-01-02", "2020-07-06"])
_COLS = ["open", "high", "low", "close", "adj_close", "volume"]


def membership_span(since: str = "2011-12-01") -> dict[str, tuple[pd.Timestamp, pd.Timestamp]]:
    """First and last day each series was an index member (from `since` on)."""
    hist = universe.load_pit_history()
    hist = pd.concat([hist[hist["date"] <= since].tail(1), hist[hist["date"] > since]])
    dates = hist["date"].clip(lower=pd.Timestamp(since)).tolist()
    ends = dates[1:] + [pd.Timestamp.today().normalize()]
    span: dict[str, tuple] = {}
    for start, end, members in zip(dates, ends, hist["members"]):
        for s in universe.members_on(start, members):
            span[s] = (span[s][0], end) if s in span else (start, end)
    return span


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df[_COLS].apply(pd.to_numeric, errors="coerce")
    df = df[(df["close"] > 0) & (df["adj_close"] > 0)]
    for c in ("open", "high", "low"):
        df[c] = df[c].where(df[c] > 0, df["close"])
    df["high"] = df[["open", "high", "low", "close"]].max(axis=1)
    df["low"] = df[["open", "high", "low", "close"]].min(axis=1)
    df.index.name = "date"
    return df[~df.index.duplicated(keep="last")].sort_index()


def _fnspid_index() -> dict[str, str]:
    if not FNSPID_ZIP.exists():
        return {}
    with zipfile.ZipFile(FNSPID_ZIP) as z:
        return {n.split("/")[-1][:-4].upper(): n for n in z.namelist()
                if n.endswith(".csv") and "__MACOSX" not in n}


def _backwards(step: pd.Series) -> pd.Series:
    """Factor that moves every row onto the basis of the last one."""
    return step[::-1].cumprod()[::-1].shift(-1).fillna(1.0)


def one_basis(df: pd.DataFrame) -> pd.DataFrame:
    """Repair the joints where the pieces of an FNSPID file meet.

    The archive was put together from downloads of different years. Each piece only
    knows the splits and dividends up to its own download day:

      split      the price jumps (Vapotherm: x 8 on 2020-07-06). The true move of that
                 one day is lost; it counts as zero.
      dividends  adj_close jumps (Pioneer: -20 % on 2020-07-06, the share gained 2 %).
                 A real dividend can only raise adj_close/close: every fall is a joint.
    """
    r = (df["close"] / df["close"].shift(1)).fillna(1.0)
    f = _backwards(r.where((np.abs(np.log(r)) > np.log(1.3)) & df.index.isin(FNSPID_JOINTS), 1.0))
    df = df.assign(volume=df["volume"] / f, **{c: df[c] * f for c in ("open", "high", "low", "close", "adj_close")})
    q = df["adj_close"] / df["close"]
    step = (q / q.shift(1)).fillna(1.0)
    joint = (step < 0.999) | ((step > 1.001) & df.index.isin(FNSPID_JOINTS))
    return df.assign(adj_close=df["adj_close"] * _backwards(step.where(joint, 1.0)))


def _read_fnspid(z: zipfile.ZipFile, name: str) -> pd.DataFrame:
    d = pd.read_csv(io.BytesIO(z.read(name)))
    d.columns = [c.lower().replace(" ", "_") for c in d.columns]
    d.index = pd.to_datetime(d.pop("date"))
    return one_basis(_clean(d))


def _read_beta(wanted: list[str]) -> dict[str, pd.DataFrame]:
    """Yahoo closes are split-adjusted; dividends are folded in here."""
    path = BETA_DIR / "stock_prices.parquet"
    if not path.exists():
        return {}
    px = pd.read_parquet(path, filters=[("symbol", "in", wanted)])
    div_path = BETA_DIR / "stock_dividend_events.parquet"
    div = (pd.read_parquet(div_path, filters=[("symbol", "in", wanted)])
           if div_path.exists() else pd.DataFrame(columns=["symbol", "report_date", "amount"]))
    amount = next((c for c in div.columns if c not in ("symbol", "report_date")), None)
    out = {}
    for sym, d in px.groupby("symbol"):
        d = d.assign(date=pd.to_datetime(d["report_date"])).set_index("date").sort_index()
        d = d[["open", "high", "low", "close", "volume"]].astype(float)
        d = d[~d.index.duplicated(keep="last")]
        factor = pd.Series(1.0, index=d.index)
        own = div[div["symbol"] == sym]
        if amount and len(own):
            cash = pd.to_numeric(own[amount], errors="coerce")
            cash.index = pd.to_datetime(own["report_date"])
            cash = cash.groupby(level=0).sum().reindex(d.index).fillna(0.0)
            step = 1 - cash / d["close"].shift(1)
            factor = step.where((step > 0.2) & (step <= 1), 1.0)
            factor = factor[::-1].cumprod()[::-1].shift(-1).fillna(1.0)
        d["adj_close"] = d["close"] * factor
        out[sym] = _clean(d)
    return out


def _covers(df: pd.DataFrame, span: tuple[pd.Timestamp, pd.Timestamp]) -> bool:
    start, end = span
    begin = max(start, pd.Timestamp("2011-12-31"))
    overlap = df[(df.index >= begin) & (df.index <= end)]
    return len(overlap) >= 60 and df.index.min() <= begin + pd.Timedelta(days=1200)


def _jumps(df: pd.DataFrame) -> int:
    r = df["adj_close"].pct_change().abs()
    return int((r > 0.7).sum())


def import_missing(verbose: bool = True) -> pd.DataFrame:
    """Write a price file for every former member that has none (or a stub)."""
    span = membership_span()
    have = {p.stem: p for p in config.PRICES_DIR.glob("*.parquet")}

    def is_stub(s: str) -> bool:
        idx = pd.read_parquet(have[s], columns=["close"]).index
        a, b = span[s]
        need = pd.bdate_range(max(a, pd.Timestamp("2012-01-03")), min(b, idx.max()))
        return len(idx) < 60 or len(idx[(idx >= a) & (idx <= b)]) < 0.5 * len(need)

    todo = [s for s in span if s not in have or is_stub(s)]
    old_names: dict[str, list[str]] = {}
    for old in universe.RENAMED:
        old_names.setdefault(universe.series_id(old), []).append(old)
    beta = _read_beta(sorted(set(todo) | {o for s in todo for o in old_names.get(s, [])}))
    index = _fnspid_index()
    rows = []
    with zipfile.ZipFile(FNSPID_ZIP) if index else io.BytesIO() as z:
        for s in todo:
            best, best_src, best_days = None, None, 0
            a, b = span[s]
            for cand in [s, *old_names.get(s, [])]:
                for src, df in (("beta", beta.get(cand)),
                                ("fnspid", _read_fnspid(z, index[cand]) if cand in index else None)):
                    if df is None or df.empty or f"{src}:{cand}" in WRONG_COMPANY or not _covers(df, span[s]):
                        continue
                    df = df[df.index <= b + pd.Timedelta(days=5)]
                    recent = df[df.index >= "2011-06-01"]
                    if _jumps(recent) >= 3:
                        continue
                    days = len(df[(df.index >= a) & (df.index <= b)])
                    if days > best_days:
                        best, best_src, best_days = recent, f"{src}:{cand}", days
            need = len(pd.bdate_range(max(a, pd.Timestamp("2012-01-03")), b))
            if best is not None:
                db.write_prices(s, best)
            rows.append({"symbol": s, "source": best_src or "", "member_from": a.date(),
                         "member_to": b.date(), "first": best.index.min().date() if best is not None else "",
                         "last": best.index.max().date() if best is not None else "",
                         "coverage": round(min(best_days / max(need, 1), 1.0), 3)})
    reg = pd.DataFrame(rows)
    if REGISTRY.exists():
        old = pd.read_csv(REGISTRY)
        reg = pd.concat([old[~old["symbol"].isin(reg["symbol"])], reg], ignore_index=True)
    reg.sort_values("symbol").to_csv(REGISTRY, index=False)
    if verbose:
        got = reg["source"].fillna("").ne("")
        print(f"ehemalige Mitglieder ergänzt: {int(got.sum())}, ohne Kursquelle: {int((~got).sum())}")
    return reg


def former_members() -> dict[str, str]:
    """Former index members and the archive ("beta" or "fnspid") that knows them under their own ticker."""
    if not REGISTRY.exists():
        return {}
    d = pd.read_csv(REGISTRY, dtype=str, keep_default_na=False)
    return {s: src.partition(":")[0] for s, src in zip(d["symbol"], d["source"]) if src.partition(":")[2] == s}


def coverage_by_year(ids: list[str] | None = None) -> pd.DataFrame:
    """Share of index members with usable prices, per year (survivorship check)."""
    ids = ids or [p.stem for p in config.PRICES_DIR.glob("*.parquet")]
    span = {}
    for s in ids:
        idx = pd.read_parquet(config.PRICES_DIR / f"{s}.parquet", columns=["close"]).index
        if len(idx):
            span[s] = idx
    days = pd.DatetimeIndex([f"{y}-06-28" for y in range(2012, pd.Timestamp.today().year + 1)])
    mask = universe.membership_mask(days, sorted(span))
    hist = universe.load_pit_history()
    out = []
    for d in days:
        members = hist[hist["date"] <= d]["members"].iloc[-1]
        ok = sum(1 for s in mask.columns[mask.loc[d].values]
                 if np.any((span[s] >= d - pd.Timedelta(days=6)) & (span[s] <= d + pd.Timedelta(days=6))))
        out.append({"year": d.year, "members": len(members), "with_prices": ok,
                    "share": round(ok / len(members), 3)})
    return pd.DataFrame(out)
