"""The trading universe: the ~1,500 most traded US companies of each day.

The 500 index heavyweights are the best researched companies in the world;
there is little left to discover from public news. The next thousand companies
get far less attention, so news takes longer to be priced in. The selection
follows traded value *at the time*, never today's list, and it contains
companies that have since been bought, gone bankrupt, left the index or changed
their name.

`import_archives()` builds three things from two open price archives:

  data/meta/us_companies.csv   the register: symbol, source, cik, name, sic, sector, industry
  data/meta/tickers.csv        whom a ticker meant from when until when, if it was not always the same
  data/prices/*.parquet        one price file per company

Tickers are no identity: they are changed, sold and reused. Who is behind a price
series is decided by the SEC number and tested by the market itself: a share moves
on the days on which its own company reports (see `evidence`).
"""
from __future__ import annotations

import glob
import io
import re
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
import pandas as pd

import config
from src import machine
from src.data import companies, prices, sec_events, universe
from src.data.price_archive import FNSPID_JOINTS, clean, one_basis
from src.storage import db

RAW = config.DATA_DIR / "raw"
FNSPID_ZIP = RAW / "fnspid_prices" / "Stock_price" / "full_history.zip"
BETA = RAW / "defeatbeta" / "data" / "US"
REGISTRY = config.META_DIR / "us_companies.csv"
START = "2011-12-23"
POOL = 2000                       # wider than the 1,500 that are finally traded
_COLS = ["open", "high", "low", "close", "adj_close", "volume"]
CERTAIN = 1.5                     # evidence() needed to accept a company: 2 % of the true ones fail, 5 % of wrong ones pass


# ------------------------------------------------------------- readers ----

def _fnspid_part(job: tuple[str, list[str]]) -> dict[str, pd.DataFrame]:
    path, names = job
    out = {}
    with zipfile.ZipFile(path) as z:
        for n in names:
            try:
                d = pd.read_csv(io.BytesIO(z.read(n)))
                d.columns = [c.lower().replace(" ", "_") for c in d.columns]
                d = d[d["date"] >= START].drop_duplicates("date").sort_values("date")
                if len(d) < 130:
                    continue
                d.index = pd.DatetimeIndex(pd.to_datetime(d["date"]), name="date")
                d = d[_COLS].astype(np.float64)
                out[n.split("/")[-1][:-4].upper()] = d[(d["close"] > 0) & (d["adj_close"] > 0)]
            except (ValueError, KeyError, TypeError):
                continue
    return out


def read_fnspid(workers: int = 12) -> dict[str, pd.DataFrame]:
    with zipfile.ZipFile(FNSPID_ZIP) as z:
        names = [n for n in z.namelist() if n.endswith(".csv") and "__MACOSX" not in n]
    jobs = [(str(FNSPID_ZIP), names[i::workers * 4]) for i in range(workers * 4)]
    with ProcessPoolExecutor(workers) as pool:
        return {k: v for part in pool.map(_fnspid_part, jobs) for k, v in part.items()}


def read_beta(symbols: set[str] | None, without: set[str] = frozenset()) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """(symbol code, date, [open high low close volume]) sorted by symbol and date. None = every symbol."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    path = BETA / "stock_prices.parquet"
    cols = ["symbol", "report_date", "open", "high", "low", "close", "volume"]
    keep, skip = pa.array(sorted(symbols or [""])), pa.array(sorted(without | {""}))
    codes, dates, vals = [], [], []
    names: dict[str, int] = {}
    pf = pq.ParquetFile(path)

    def one(g: int):
        t = pq.ParquetFile(path).read_row_group(g, columns=cols)
        mine = pc.invert(pc.is_in(t["symbol"], skip)) if symbols is None else pc.is_in(t["symbol"], keep)
        t = t.filter(pc.and_(mine, pc.greater_equal(t["report_date"].cast(pa.string()), START)))
        if not t.num_rows:
            return None
        s = t["symbol"].combine_chunks().dictionary_encode()
        d = t["report_date"].cast(pa.string()).combine_chunks().dictionary_encode()
        day = pd.to_datetime(d.dictionary.to_pylist()).values.astype("datetime64[D]")
        v = np.column_stack([t[c].cast(pa.float64()).to_numpy() for c in cols[2:]])
        return s.dictionary.to_pylist(), s.indices.to_numpy(), day[d.indices.to_numpy()], v

    with ThreadPoolExecutor(8) as pool:
        for r in pool.map(one, range(pf.num_row_groups)):
            if r is None:
                continue
            syms, c, d, v = r
            code = np.array([names.setdefault(s, len(names)) for s in syms])
            codes.append(code[c]); dates.append(d); vals.append(v)
    code, date, val = np.concatenate(codes), np.concatenate(dates), np.concatenate(vals)
    order = np.lexsort((date, code))
    return code[order], date[order], val[order], list(names)


def _dividends(symbols: set[str]) -> dict[str, pd.Series]:
    d = pd.read_parquet(BETA / "stock_dividend_events.parquet")
    d = d[d["symbol"].isin(symbols)]
    col = next(c for c in d.columns if c not in ("symbol", "report_date"))
    d = d.assign(day=pd.to_datetime(d["report_date"]), cash=pd.to_numeric(d[col], errors="coerce"))
    return {s: g.groupby("day")["cash"].sum() for s, g in d.groupby("symbol")}


def _with_dividends(df: pd.DataFrame, cash: pd.Series | None) -> pd.DataFrame:
    factor = np.ones(len(df))
    if cash is not None and len(df) > 1:
        c = cash.reindex(df.index).fillna(0.0).to_numpy()
        step = np.ones(len(df))
        step[1:] = 1 - c[1:] / df["close"].to_numpy()[:-1]
        step = np.where((step > 0.2) & (step <= 1), step, 1.0)
        factor = np.r_[np.cumprod(step[::-1])[::-1][1:], 1.0]
    return df.assign(adj_close=df["close"] * factor)[_COLS]


# ----------------------------------------------------- company identities ----

def ticker_to_cik() -> tuple[dict[str, str], pd.DataFrame]:
    """Current tickers -> CIK, and which CIK used which ticker in which year (columns tk, cik, year, n, first, last).

    The table comes from the file names of SEC documents, which start with the
    ticker the company had at the time (twtr-20221027.htm).
    """
    cur = sec_events.current_cik_table()
    parts = []
    for f in sorted(glob.glob(str(sec_events.RAW / "filings" / "*.parquet"))):
        d = pd.read_parquet(f, columns=["cik", "filing_date", "primary_document"])
        d["year"] = d["filing_date"].astype(str).str[:4]
        d = d[d["year"] >= "2013"]
        d["tk"] = d["primary_document"].fillna("").str.lower().str.extract(r"^([a-z]{1,5})-?_?\d{8}")[0].str.upper()
        parts.append(d.dropna(subset=["tk"])[["tk", "cik", "year", "filing_date"]])
    used = pd.concat(parts).groupby(["tk", "cik", "year"])["filing_date"].agg(n="size", first="min", last="max").reset_index()
    return cur, used.astype({"year": int})


def report_days() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per SEC number: the days of its reports (8-K), and which of them brought quarterly results."""
    parts = [pd.read_parquet(f, columns=["cik", "item_code", "knowledge_date"])
             for f in sorted(glob.glob(str(sec_events.RAW / "items" / "*.parquet")))]
    d = pd.concat(parts)
    d["day"] = d.pop("knowledge_date").dt.tz_localize(None).to_numpy().astype("datetime64[D]")
    d["results"] = d.pop("item_code") == "2.02"
    d = d.groupby(["cik", "day"], as_index=False)["results"].max()
    return {c: (g["day"].to_numpy().astype("datetime64[D]"), g["results"].to_numpy()) for c, g in d.groupby("cik")}


def _reaction(days: np.ndarray, close: np.ndarray, volume: np.ndarray, reports: np.ndarray, around: int = 10) -> float:
    """t value: do volume and price move more on these days than on the days around them?"""
    i = np.searchsorted(days, reports)
    inside = (i >= around) & (i < len(days) - around - 1)
    i, reports = i[inside], reports[inside]
    i = np.unique(i[(days[i] - reports) <= np.timedelta64(4, "D")])
    if len(i) < 5:
        return 0.0
    level, move = np.log(volume), np.abs(np.diff(np.log(close), prepend=np.log(close[:1])))
    near = i[:, None] + np.array([k for k in range(-around, around + 1) if abs(k) > 2])
    score = np.zeros(len(i))
    for x, y in ((level, None), (move, 1e-3)):
        two = np.maximum(x[:-1], x[1:])                      # the reaction may come on the next morning
        more = two[i] - two[near].mean(1) if y is None else np.log((two[i] + y) / (two[near].mean(1) + y))
        score += more / (more.std(ddof=1) + 0.05)
    return float(score.mean() / (score.std(ddof=1) / np.sqrt(len(i)) + 0.05))


def evidence(days: np.ndarray, close: np.ndarray, volume: np.ndarray, reports: np.ndarray, results: np.ndarray) -> float:
    """Do these reports belong to this share? 0 is chance, 1.5 is likely, 3 is certain.

    News makes people trade. On the days of its own reports, and most of all of its
    quarterly results, a share moves more than on the days around them. With the reports
    of another company it does not, although all report within the same few weeks.
    """
    ok = (volume > 0) & (close > 0)
    x = days[ok].astype("datetime64[D]"), close[ok], volume[ok]
    return (_reaction(*x, reports[results]) + _reaction(*x, reports)) / 1.5


def numbers_today(symbols: set[str], used: pd.DataFrame) -> dict[str, str]:
    """SEC number of shares that still trade, from the tables of today.

    A ticker is reused after a company has gone. If the SEC lists it for a foreign
    company or a fund today, the share gets no number: that of an earlier owner would
    attach the accounts of a different company (Sea Ltd. trades as SE, once Spectra Energy).
    """
    cur, today = sec_events.current_cik_table(), sec_events.official_cik_table()
    filers = set(cur.values())
    out = {}
    for s in symbols:
        if s in cur:
            out[s] = cur[s]
        elif today.get(s) in filers:          # the archive lists one ticker per company: a second share class?
            u = used[used["tk"] == s]
            most = u.groupby("cik")["n"].sum().idxmax() if len(u) else None
            if most == today[s] or re.fullmatch(r"[A-Z]{4}[BK]|[A-Z]+-[AB]", s):         # not preferred shares or notes
                out[s] = today[s]
    return out


class Identities:
    """Finds the company behind a share that has no number today."""

    def __init__(self, cur: dict[str, str], used: pd.DataFrame, reports: dict[str, tuple[np.ndarray, np.ndarray]]):
        self.cur, self.reports = cur, reports
        self.used = {t: g for t, g in used.groupby("tk")}

    def filed(self, name: str, number: str) -> tuple[np.ndarray, np.ndarray]:
        """Days of all reports of a company and its predecessors, and which brought results."""
        spans = {c: (a, b) for c, a, b in sec_events.numbers(name, sec_events.GONE, sec_events.BEFORE, sec_events.JOINT)}
        spans.setdefault(number, ("", ""))
        days, results = [np.array([], "datetime64[D]")], [np.array([], bool)]
        for c, (a, b) in spans.items():
            if c in self.reports:
                d, r = self.reports[c]
                own = (d >= np.datetime64(a or "1990-01-01")) & (d < np.datetime64(b or "2200-01-01"))
                days.append(d[own]); results.append(r[own])
        return np.concatenate(days), np.concatenate(results)

    def fits(self, name: str, number: str, f: pd.DataFrame) -> tuple[int, float]:
        """(results reported while the share traded, evidence that they are its own)."""
        when, results = self.filed(name, number)
        days = f.index.values.astype("datetime64[D]")
        now = (when >= days[0]) & (when <= days[-1])
        n = int((now & results).sum())
        return n, evidence(days, f["close"].to_numpy(), f["volume"].to_numpy(), when[now], results[now]) if n else 0.0

    def number(self, name: str, f: pd.DataFrame, later: str | None = None) -> str | None:
        """SEC number of the company whose reports moved this share, None if nobody fits.

        `later`: number of the same ticker a day later at the same price.
        """
        first, last = f.index[0].year, f.index[-1].year
        ticker = name.removesuffix(".OLD")
        table = self.used.get(ticker, pd.DataFrame({"cik": [], "year": [], "n": []}))
        then = table[table["year"].between(max(first, last - 5), last + 1)].groupby("cik")["n"].sum().sort_values(ascending=False)
        usual = then.index[0] if len(then) and then.iloc[0] >= 0.8 * then.sum() else None    # one company used the ticker
        guess = [later, self.cur.get(ticker), *then.index[:3], *table.groupby("cik")["n"].sum().nlargest(2).index]
        if name in sec_events.GONE:
            guess = [sec_events.numbers(name, sec_events.GONE)[0][0]]
        best, top = None, CERTAIN
        for c in dict.fromkeys(g for g in guess if g):
            n, score = self.fits(name, c, f)
            if not n:
                continue
            if name in sec_events.GONE:
                score += 100                                  # looked up by hand
            elif c in (later, usual):                         # likely from the start: reject only if the market disagrees
                score += 1.2 if n >= 12 else 2.5
            if score > top:
                best, top = c, score
        return best


def _sectors(reg: pd.DataFrame) -> pd.DataFrame:
    """Sector/industry from Yahoo; vanished companies get what companies with the
    same SEC industry code have today."""
    prof = pd.read_parquet(BETA / "stock_profile.parquet", columns=["symbol", "sector", "industry"])
    prof = prof[prof["sector"].fillna("") != ""].drop_duplicates("symbol").set_index("symbol")
    em = pd.read_parquet(sec_events.RAW / "entity_map" / "part-00000.parquet",
                         columns=["cik", "sic", "company_name", "valid_to"])
    em["cik"] = em["cik"].map(sec_events._pad)
    em = em.sort_values("valid_to", na_position="last")
    sic = em.dropna(subset=["sic"]).drop_duplicates("cik", keep="last").set_index("cik")["sic"].astype(str)
    name = em.dropna(subset=["company_name"]).drop_duplicates("cik", keep="last").set_index("cik")["company_name"]
    reg["name"] = reg["cik"].map(name)
    reg["sic"] = reg["cik"].map(sic)
    reg["sector"] = reg["symbol"].map(prof["sector"])
    reg["industry"] = reg["symbol"].map(prof["industry"])
    for s, (nm, sec, ind) in companies.MANUAL.items():
        reg.loc[reg["symbol"] == s, ["name", "sector", "industry"]] = [nm, sec, ind]
    known = reg.dropna(subset=["sic", "sector", "industry"])
    pair = known.groupby("sic")[["sector", "industry"]].agg(lambda x: x.value_counts().index[0])
    major = known.assign(m=known["sic"].str[:2]).groupby("m")[["sector", "industry"]] \
        .agg(lambda x: x.value_counts().index[0])
    for col in ("sector", "industry"):
        reg[col] = reg[col].fillna(reg["sic"].map(pair[col])).fillna(reg["sic"].str[:2].map(major[col]))
    return reg


# -------------------------------------------------------------- import ----

def _owners(f: pd.DataFrame, joints: list | pd.DatetimeIndex = ()) -> list[pd.DataFrame]:
    """The parts of a price series that can belong to different companies. A long pause in
    trading means a new owner of the ticker; an FNSPID file also changes at its `joints`."""
    pause = np.r_[False, np.diff(f.index.values) > np.timedelta64(45, "D")]
    cut = np.cumsum(pause) * 10 + np.searchsorted(pd.DatetimeIndex(joints).values, f.index.values, side="right")
    return [p for _, p in f.groupby(cut)]


def _same_share(p: pd.DataFrame, now: pd.Series) -> bool:
    """Does the piece show the same share as the Yahoo closes `now`? Daily returns tell."""
    both = p.index.intersection(now.index)
    if len(both) < 60:
        return False
    x, y = p.loc[both, "close"].pct_change().to_numpy()[1:], now[both].pct_change().to_numpy()[1:]
    ok = np.isfinite(x) & np.isfinite(y)
    return bool(np.median(np.abs(x[ok] - y[ok])) < 0.004)


def sort_by_owner(ticker: str, f: pd.DataFrame, now: pd.Series | None, who: Identities) -> dict[str, tuple[str, pd.DataFrame]]:
    """Companies in one FNSPID file that the Yahoo archive does not have: id -> (SEC number, prices).

    Each piece can belong to another owner of the ticker: "RDUS" is Schnitzer Steel, then
    Radius Health, then Schnitzer again.
    """
    pieces = [p for p in _owners(f, FNSPID_JOINTS) if len(p) >= 60]
    if now is not None:
        new = [(p, len(p.index.intersection(now.index)) >= 60) for p in pieces if not _same_share(p, now)]
        pieces = [q for q in (p if both else p[p.index < now.index[0]] for p, both in new) if len(q) >= 60]
    name = ticker if now is None else f"{ticker}.OLD"
    found: dict[str, list[pd.DataFrame]] = {}
    after, number = None, None
    for p in reversed(pieces):
        smooth = after is not None and (after.index[0] - p.index[-1]).days <= 10 \
            and abs(np.log(after["close"].iloc[0] / p["close"].iloc[-1])) < 0.15
        number = who.number(name, p, number if smooth else None)
        after = p
        if number:
            found.setdefault(number, []).insert(0, p)
    out = {}
    for number, parts in found.items():                      # the latest owner comes first
        d = one_basis(pd.concat(parts))
        when, _ = who.filed(name, number)                    # before and after its reports the ticker was somebody else's
        d = d[(d.index >= when.min() - np.timedelta64(100, "D")) & (d.index <= when.max() + np.timedelta64(30, "D"))]
        if len(d) >= 250:
            out[name] = (number, d)
        name = f"{ticker}.OLD"
        if name in out:
            break
    return out


def _goes_on(new: pd.DataFrame, old: pd.DataFrame) -> bool:
    """Is `new` the share that `old` was until its last day, while its own past shows something else or is missing?"""
    rest = new[new.index > old.index[-1]]
    if not len(rest) or (rest.index[0] - old.index[-1]).days > 10:
        return False
    both = new.index.intersection(old.index)
    if new.index[0] <= old.index[0] + pd.Timedelta(days=10) and _same_share(new, old["close"]):
        return False                                          # it has the whole past already
    end = both[-5:]
    equal = ((new.loc[end, "close"] / old.loc[end, "close"] - 1).abs() < 0.01).sum() >= 3
    smooth = abs(np.log(rest["close"].iloc[0] / old["close"].iloc[-1])) < 0.15
    traded = [float((f["close"] * f["volume"]).median()) for f in (rest.head(60), old.tail(60))]
    return bool((equal or smooth) and traded[0] > 0.2 * traded[1])


def _same_claim(shares: dict[str, pd.DataFrame], who: Identities) -> tuple[set[str], dict[str, str]]:
    """Several shares belong to one company by their number -> (wrong ones, {new ticker: old ticker}).

    Wrong are those that move differently at the same time: the ticker EDC is a fund, although Educational
    Development files as "edc-20200531.htm" (it trades as EDUC); or a bond still trades after the share has gone.
    But a living share can also be right today and wrong in the past: Gold.com trades as GOLD since 2026,
    before that the ticker belonged to Barrick.
    """
    wrong, renamed = set(), {}
    if len(shares) < 2:
        return wrong, renamed
    score = {s: who.fits(s, f.attrs["cik"], f)[1] for s, f in shares.items()}
    order = sorted(shares, key=lambda s: -score[s])
    for k, s in enumerate(order):
        for t in order[:k]:
            if s not in renamed and score[t] >= 1 and shares[s].index[-1] > shares[t].index[-1] and _goes_on(shares[s], shares[t]):
                renamed[s] = t
    for k, s in enumerate(order):
        for t in order[:k]:
            both = shares[s].index.intersection(shares[t].index)
            if t in wrong or s in sec_events.GONE or len(both) < 60 or renamed.get(s) == t or renamed.get(t) == s:
                continue
            x, y = (shares[q].loc[both, "close"].pct_change().clip(-0.2, 0.2).to_numpy()[1:] for q in (s, t))
            if not np.corrcoef(x, y)[0, 1] >= 0.5:            # not even two share classes of one company
                wrong.add(s)
    return wrong, {new: old for new, old in renamed.items() if new not in wrong and old not in wrong}


def _renamed(series: dict[str, pd.Series], gone: set[str]) -> dict[str, str]:
    """Vanished series that show the same share as another one: old id -> id to keep.

    A renamed company appears in the archives under both symbols. A share that still
    trades stays; between two vanished ones the longer-lived one does.
    """
    import torch
    order = sorted(series, key=lambda s: (s in gone, -series[s].index[-1].toordinal(), -len(series[s]), s))
    grid = pd.bdate_range("2012-01-03", max(c.index[-1] for c in series.values()))
    ret = np.full((len(grid), len(order)), np.nan, np.float32)
    for k, s in enumerate(order):
        ret[:, k] = series[s].pct_change(fill_method=None).reindex(grid).to_numpy(np.float32)
    dev = machine.device()
    r = torch.from_numpy(ret).to(dev)
    out: dict[str, str] = {}
    for k, s in enumerate(order):
        if s not in gone or k == 0:
            continue
        x = r[:, k:k + 1]
        ok = torch.isfinite(x) & torch.isfinite(r[:, :k])
        n = ok.sum(0)
        same = (((x - r[:, :k]).abs() < 0.0015) & ok).sum(0) / n.clamp_min(1)
        same = torch.where(n < 100, torch.zeros_like(same), same)
        j = int(same.argmax())
        if float(same[j]) > 0.93:
            out[s] = out.get(order[j], order[j])
    return out


def import_archives(verbose: bool = True) -> pd.DataFrame:
    """Select the companies, find out who is who, write price files + registry."""
    def log(*a):
        if verbose:
            print("  ", *a, flush=True)

    etf = set(universe.etf_symbols())
    have = {p.stem for p in config.PRICES_DIR.glob("*.parquet")} & set(universe.symbols())
    code, date, val, names = read_beta(None, without=etf)
    log(f"Yahoo-Archiv: {len(names):,} Reihen, {len(code):,} Kurse")
    old = read_fnspid()
    log(f"FNSPID-Archiv: {len(old):,} Reihen")
    start = np.flatnonzero(np.r_[True, code[1:] != code[:-1]])
    where = {names[code[a]]: (a, b) for a, b in zip(start, np.r_[start[1:], len(code)])}
    newest = date.max() - np.timedelta64(14, "D")
    living = {s for s, (_, b) in where.items() if date[b - 1] >= newest} | have

    # Who is who? A share counts only if its company reported results to the SEC while it traded.
    cur, used = ticker_to_cik()
    who = Identities(cur, used, report_days())
    prof = pd.read_parquet(BETA / "stock_profile.parquet", columns=["symbol", "sector"])
    listed = set(prof.loc[prof["sector"].fillna("") != "", "symbol"]) | have
    today = set(sec_events.official_cik_table())
    official = numbers_today(living, used)
    div = _dividends(set(names))
    shares: dict[str, pd.DataFrame] = {}
    source: dict[str, str] = {}

    def add(s: str, number: str, f: pd.DataFrame, origin: str) -> None:
        f.attrs["cik"] = number
        shares[s], source[s] = f, origin

    for s in sorted(set(where) | have):
        if s in have:
            if s in official:
                add(s, official[s], db.read_prices(s), "index")          # Yahoo itself, not the archive
            continue
        a, b = where[s]
        f = pd.DataFrame(val[a:b], columns=_COLS[:4] + ["volume"], index=pd.DatetimeIndex(date[a:b], name="date"))
        f = f[(f["close"] > 0) & (f.index >= db.SINCE.get(s, START)) & ~f.index.duplicated(keep="last")]
        parts = _owners(f)
        if not parts or (s not in official and s in today and s not in sec_events.GONE):
            continue
        main = parts[-1] if s in living else max(parts, key=len)
        number = official.get(s)
        if number is None:
            number = who.number(s, main) if len(main) >= 130 else None
        elif s not in listed and not who.filed(s, number)[1].any():
            number = None
        if number:
            add(s, number, _with_dividends(main, div.get(s)), "yahoo")
        for p in reversed([p for p in parts if p is not main and len(p) >= 250]):
            if f"{s}.OLD" not in shares and (number := who.number(f"{s}.OLD", p)):
                add(f"{s}.OLD", number, _with_dividends(p, div.get(s)), "yahoo")
    for t, f in old.items():
        if t in etf:
            continue
        a, b = where.get(t, (0, 0))
        now = pd.Series(val[a:b, 3], index=pd.DatetimeIndex(date[a:b])) if t in where else None
        now = now[~now.index.duplicated()] if now is not None else None
        for s, (number, d) in sort_by_owner(t, f[f.index >= db.SINCE.get(t, START)], now, who).items():
            if s not in shares:
                add(s, number, d, "fnspid")
    claims: dict[str, dict[str, pd.DataFrame]] = {}
    for s, f in shares.items():
        claims.setdefault(f.attrs["cik"], {})[s] = f
    until: dict[str, tuple[str, pd.Timestamp]] = {}          # old ticker -> (share it became, last day)
    moved: dict[str, pd.Timestamp] = {}                      # living share -> last day under its old ticker
    began = {s: f.index[0] for s, f in shares.items()}
    wrong = 0
    for claim in claims.values():
        bad, renamed = _same_claim(claim, who)
        for new, before in renamed.items():
            f, g = shares[new], shares[before]
            both = f.index.intersection(g.index)
            other = both[((f.loc[both, "close"] / g.loc[both, "close"] - 1).abs() > 0.01).to_numpy()]
            first = f[f.index <= other[-1]] if len(other) else f.iloc[:0]       # the company that had the ticker before
            if f"{new}.OLD" not in shares and len(first) >= 250 and (number := who.number(f"{new}.OLD", first)):
                add(f"{new}.OLD", number, first.copy(), "yahoo")
            f = f[f.index > g.index[-1]]
            g = g.assign(adj_close=g["adj_close"] * float(f["adj_close"].iloc[0] / f["close"].iloc[0]))
            add(new, f.attrs["cik"], pd.concat([g, f]), "joined")
            until[before] = (new, g.index[-1])
            moved[new] = g.index[-1]
        for s in bad | {t for t in renamed.values()}:
            del shares[s]
        wrong += len(bad)
    gone = {s for s in shares if s not in living}
    log(f"Firmen mit SEC-Berichten: {len(shares):,}, davon verschwunden: {len(gone):,}, falsch zugeordnet: {wrong}")

    # Rank by traded value per quarter.
    m0 = pd.Timestamp(START).year * 12 + pd.Timestamp(START).month - 1
    all_names = sorted(shares)
    table = np.zeros((len(all_names), (int(date.max().astype("datetime64[M]").astype(int)) + 1970 * 12 - m0) // 3 + 1))
    for i, s in enumerate(all_names):
        f = shares[s]
        f = f[f.index >= START]
        q = (f.index.year * 12 + f.index.month - 1 - m0).to_numpy() // 3
        days = np.bincount(q, minlength=table.shape[1])
        value = np.bincount(q, np.nan_to_num((f["close"] * f["volume"]).to_numpy()), table.shape[1])
        table[i] = np.where(days >= 30, value / np.maximum(days, 1), 0.0)
    rank = (-table).argsort(0).argsort(0)
    pick = ((rank < POOL) & (table > 0)).any(1)
    chosen = {s for s, p in zip(all_names, pick) if p} | (have & set(shares))
    log(f"jemals unter den {POOL} umsatzstärksten: {len(chosen):,} (davon verschwunden: {len(chosen & gone):,})")
    # after a change of ticker Yahoo lists the share under both for a while; the SEC knows only the new one
    drop = _renamed({s: shares[s]["close"] for s in chosen}, gone | {s for s in chosen if s not in today})
    chosen -= set(drop)
    log(f"Umbenennungen erkannt (doppelt geführt): {len(drop)}")
    until |= {s: (new, shares[s].index[-1]) for s, new in drop.items()}
    until |= {s: (s, shares[s].index[-1]) for s in chosen if s.endswith(".OLD")}
    began |= {s: shares[s].index[0] for s in shares}
    rest = {}                                                # nobody's old tickers: did they become one of the companies?
    for s in (set(where) | set(old)) - set(shares) - living - etf - set(until):
        a, b = where.get(s, (0, 0))
        c = pd.Series(val[a:b, 3], index=pd.DatetimeIndex(date[a:b])) if s in where else old[s]["close"]
        rest[s] = c[(c > 0) & ~c.index.duplicated()]
    rest = {s: c for s, c in rest.items() if len(c) >= 130}
    for s, new in _renamed({s: shares[s]["close"] for s in chosen} | rest, set(rest)).items():
        if new in chosen:
            until[s], began[s] = (new, rest[s].index[-1]), rest[s].index[0]
    _write_tickers({s: (new, began[s], day) for s, (new, day) in until.items() if new in chosen},
                   {s: shares[s] for s in chosen}, moved, used, set(names) | set(old))
    written = []

    def write(s: str) -> None:
        if source[s] == "index":
            return
        f = clean(shares[s])
        if s in living and db.price_path(s).exists():       # keep the bot's own file if it shows the same
            own = db.read_prices(s)
            if abs(own.index.min() - f.index.min()) <= pd.Timedelta(days=10) and own.index.max() >= f.index.max() - pd.Timedelta(days=5) \
                    and _same_share(f, own["close"]):
                return
        db.write_prices(s, f)
        written.append(s)

    with ThreadPoolExecutor(12) as pool:
        list(pool.map(write, chosen))
    log(f"Kursdateien neu geschrieben: {len(written):,}")
    reg = pd.DataFrame({"symbol": sorted(chosen)})
    reg["source"] = reg["symbol"].map(source)
    reg["cik"] = [shares[s].attrs["cik"] for s in reg["symbol"]]
    reg = _sectors(reg)
    reg.to_csv(REGISTRY, index=False)
    log(f"Register: {len(reg):,} Firmen, ohne Sektor: {int(reg['sector'].isna().sum())}")
    reg.attrs["written"] = sorted(written)
    return reg


def _write_tickers(until: dict[str, tuple[str, pd.Timestamp, pd.Timestamp]], shares: dict[str, pd.DataFrame],
                   moved: dict[str, pd.Timestamp], used: pd.DataFrame, taken: set[str]) -> None:
    """Write whom a ticker meant until when. Old headlines and index lists need it.

    `until`: old series -> (share it became, first day, last day); `moved`: living share -> last day under its
    old ticker. A ticker that is missing in the table has always meant the share of the same name.
    """
    cik = {s: f.attrs["cik"] for s, f in shares.items()}
    docs = used.groupby(["tk", "cik"]).agg(n=("n", "sum"), first=("first", "min"), last=("last", "max"))
    numbers = {s: {c} | {c for c, _, end in sec_events.numbers(s, sec_events.GONE, sec_events.BEFORE) if not end}
               for s, c in cik.items()}
    em = pd.read_parquet(sec_events.RAW / "entity_map" / "part-00000.parquet", columns=["cik", "valid_to"]).dropna()
    new_name = {c: sorted(pd.to_datetime(g)) for c, g in em.groupby("cik")["valid_to"]}
    rows: dict[tuple[str, str], tuple[pd.Timestamp, pd.Timestamp]] = {}
    for s, (new, first, last) in until.items():
        t = s.removesuffix(".OLD")
        again = any(o != s and o.removesuffix(".OLD") == t and cik[n] == cik[new] for o, (n, *_) in until.items())
        if not again and cik.get(t) != cik[new]:
            # The archive may end before the ticker did. Documents tell, but some companies name their files
            # after the old ticker for years; a ticker usually changes together with the name.
            filed = [pd.Timestamp(docs.at[(t, c), "last"]) for c in numbers[new] if (t, c) in docs.index]
            change = [d + pd.Timedelta(days=31) for c in numbers[new] for d in new_name.get(c, []) if d > last]
            last = max(last, min([max(filed), *change])) if filed else last
        rows[t, new] = first, last
    share = {c: s for s, c in cik.items() if not s.endswith(".OLD")}
    share |= {c: s for s in list(share.values()) for c in numbers[s] if c not in share}
    known, total = {t for t, _ in rows} | taken, docs.groupby("tk")["n"].sum()
    for (t, c), r in docs[docs["n"] >= 5].iterrows():        # no prices under the old ticker, but its documents carry it
        if c in share and t not in known:
            alone = r["n"] >= 0.9 * total[t]
            first = pd.Timestamp(r["first"])
            rows[t, share[c]] = min(first, shares[share[c]].index[0]) if alone else first, pd.Timestamp(r["last"])
    end = {}
    for (t, _), (_, last) in rows.items():
        end[t] = max(last, end.get(t, last))
    for (t, c), r in docs[docs["n"] >= 3].iterrows():        # a later owner without prices
        if t in end and c not in share and pd.Timestamp(r["last"]) > end[t]:
            rows[t, f"{t}-OLD"] = max(end[t], pd.Timestamp(r["first"])), pd.Timestamp(r["last"])
    for t, day in moved.items():
        if t in shares and f"{t}.OLD" not in shares:
            rows[t, f"{t}-OLD"] = pd.Timestamp(START), day   # somebody the register does not know
    for t, (_, day) in universe.RENAMED.items():             # looked up by hand
        new = universe.renamed(t)
        new = new if new in shares else next((s for (o, s) in rows if o == new and s in shares), None)
        if new and new != t:
            rows[t, new] = pd.Timestamp(START), pd.Timestamp(day)
    out = pd.DataFrame([(*k, *v) for k, v in rows.items()], columns=["ticker", "symbol", "since", "until"])
    ends = out[out["until"] < out["ticker"].map({t: f.index[-1] for t, f in shares.items()})].groupby("ticker")["until"].max()
    now = pd.DataFrame({"ticker": ends.index, "symbol": ends.index, "since": ends.to_numpy() + pd.Timedelta(days=1), "until": pd.NaT})
    out = pd.concat([out[out["ticker"] != out["symbol"]], now]).sort_values(["ticker", "until"], na_position="last")
    out.assign(since=pd.to_datetime(out["since"]).dt.date, until=pd.to_datetime(out["until"]).dt.date) \
        .to_csv(universe.TICKERS, index=False)


def refetch_split(only: list[str], download=prices.download_batch) -> list[str]:
    """Take the whole history from Yahoo itself for living companies that ever split their shares.

    The archive collected prices and dividends on different days. After a split in
    between they do not fit together: New Fortress Energy (1:50 in 2026) seems to
    have paid 5 $ per 10 $ share every quarter. Yahoo's own series is consistent.
    """
    d = pd.read_parquet(BETA / "stock_split_events.parquet", columns=["symbol", "report_date"])
    split = set(d.loc[pd.to_datetime(d["report_date"]) >= START, "symbol"].str.replace(".", "-", regex=False))
    reg = registry()
    newest = db.read_prices("SPY").index.max() - pd.Timedelta(days=14)
    todo = [s for s in sorted(split & set(only)) if reg.at[s, "source"] == "yahoo" and db.read_prices(s).index.max() >= newest]
    done = []
    for s, new in download(todo, start=START).items():
        df = prices.merge_history(db.read_prices(s), new)
        if df is not None:
            db.write_prices(s, df)
            done.append(s)
    return done


def registry() -> pd.DataFrame:
    return pd.read_csv(REGISTRY, dtype={"cik": str, "sic": str}, keep_default_na=False).set_index("symbol")
