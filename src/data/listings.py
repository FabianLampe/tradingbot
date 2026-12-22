"""Keeps the register up to date between two rebuilds of the history.

Companies get a new ticker, a new SEC number (a holding on top, a move abroad) or go
public. Once a week the register is compared with the SEC's own list of tickers.
Without this the bot would lose companies month by month, some of them while it holds
their shares, and would never hear of new ones.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import requests

from src.data import fundamentals, names, news_archive, news_live, prices, refresh, sec_events, universe, us_universe
from src.portfolio import strategies
from src.runtime import paper
from src.storage import db

# files with a column "symbol", and what makes a row unique
TABLES = {news_archive.ARCHIVE: ["symbol", "key", "known_at"], news_live.LIVE: ["symbol", "key", "known_at"],
          sec_events.EVENTS: ["symbol", "accession_no", "item"], fundamentals.TABLE: ["symbol", "item", "end"],
          prices.SPLITS: ["symbol", "report_date"]}
LISTS = {sec_events.CIK_FILE: ["symbol", "cik"], prices.LIVE_SPLITS: ["symbol", "report_date"]}
SHARE = r"[A-Z]{1,5}(?:-[A-Z])?"                  # no warrants, units or preferred shares


def _csv(path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _numbers() -> dict[str, list[str]]:
    """SEC numbers a company reports under today, per share."""
    d = _csv(sec_events.CIK_FILE)
    return d[(d["valid_to"] == "") & (d["joint"] == "")].groupby("symbol")["cik"].agg(list).to_dict()


# --------------------------------------------------------------- new ticker ----

def same_share(old: pd.DataFrame, new: pd.DataFrame) -> bool:
    """Do two price series show one share? Both tickers are often listed side by side for weeks."""
    both = old.index.intersection(new.index)[-5:]
    if len(both) == 5:
        return bool(((new.loc[both, "close"] / old.loc[both, "close"] - 1).abs() < 0.01).sum() >= 4)
    gap = (new.index[0] - old.index[-1]).days
    return bool(0 < gap <= 10 and abs(np.log(new["close"].iloc[0] / old["close"].iloc[-1])) < 0.25)


def new_tickers(listed: pd.DataFrame, live: list[str], load=prices.download_batch) -> dict[str, str]:
    """Living shares whose ticker no longer belongs to their company while it has another one: old -> new."""
    owner, numbers = dict(zip(listed["symbol"], listed["cik"])), _numbers()
    by = listed.groupby("cik")["symbol"].agg(list).to_dict()
    maybe = {s: [t for c in numbers.get(s, []) for t in by.get(c, [])] for s in live if owner.get(s) not in numbers.get(s, [])}
    maybe = {s: t for s, t in maybe.items() if t}
    if not maybe:
        return {}
    since = (pd.Timestamp.now() - pd.Timedelta(days=60)).strftime("%Y-%m-%d")
    fresh = load(sorted({t for ts in maybe.values() for t in ts}), start=since)
    return {s: hit for s, ts in maybe.items()
            if (hit := next((t for t in ts if t in fresh and same_share(db.read_prices(s), fresh[t])), None))}


def _hand_over(old: str, new: str, day: pd.Timestamp, d: pd.DataFrame) -> pd.DataFrame:
    """Ticker table: until `day` the ticker of `old` meant the share that is now called `new`."""
    d = d.assign(symbol=d["symbol"].replace({old: new}))
    own = (d["ticker"] == old) & (d["symbol"] == new) & d["until"].isin(["", str(day.date())])      # the day: repeated run
    if own.any():
        d.loc[own, "until"] = str(day.date())
    else:
        d.loc[len(d)] = [old, new, "", str(day.date())]
    known = d[d["ticker"] == new]
    if len(known) and not (known["symbol"] == new).any():       # until now it meant somebody else
        first = pd.Timestamp(known["until"].replace("", str(day.date())).max()) + pd.Timedelta(days=1)
        d = pd.concat([d, pd.DataFrame([[new, new, str(first.date()), ""]], columns=d.columns)])
    return d.sort_values(["ticker", "until"], key=lambda c: c.replace("", "9999"), kind="stable").reset_index(drop=True)


def rename(moves: dict[str, str]) -> None:
    """Call companies by another name in every file, the paper accounts included.

    A new name may be in use already only if it stands for the same company; then the two become one.
    The register comes last and the old price files go only after it: if the computer is switched off in
    between, the next run finds the same moves and finishes them.
    """
    if not moves:
        return
    for s in strategies.accounts():
        paper.rename(moves, s.account)
    for path, key in (TABLES | LISTS).items():
        if not path.exists():
            continue
        d = _csv(path) if path.suffix == ".csv" else pd.read_parquet(path)
        hit = d["symbol"].isin(moves)
        if hit.any():
            d["symbol"] = d["symbol"].where(~hit, d["symbol"].map(moves))
            db.save(d[~(d["symbol"].isin(moves.values()) & d.duplicated(key))], path)
    table = _csv(universe.TICKERS)
    for old, new in paper.in_order(moves):
        if db.price_path(old).exists():
            f = db.read_prices(old)
            table = _hand_over(old, new, f.index[-1], table)
            if db.price_path(new).exists() and new not in moves:       # otherwise it belongs to the one who leaves
                other = db.read_prices(new)
                f = other if len(other) >= len(f) and other.index[-1] >= f.index[-1] else f
            db.write_prices(new, f)
    db.save(table, universe.TICKERS)
    reg = _csv(us_universe.REGISTRY)
    stays, new = ~reg["symbol"].isin(moves), reg["symbol"].map(moves)
    reg = pd.concat([reg[stays], reg[~stays].assign(symbol=new[~stays])]).drop_duplicates("symbol")
    db.save(reg.sort_values("symbol"), us_universe.REGISTRY)
    for old in set(moves) - set(moves.values()):
        db.price_path(old).unlink(missing_ok=True)


def _make_room(tickers: list[str]) -> None:
    """Companies that had these tickers years ago get the ending .OLD."""
    known, moves = set(us_universe.registry().index), {}
    for t in known.intersection(tickers):
        moves[t] = f"{t}.OLD"
        while moves[t] in known:
            moves[t] += ".OLD"
    rename(moves)


def follow_tickers(listed: pd.DataFrame, live: list[str], log=print) -> dict[str, str]:
    moves = new_tickers(listed, live)
    cik, numbers = us_universe.registry()["cik"], _numbers()
    _make_room([t for s, t in moves.items() if t not in moves and cik.get(t) not in numbers.get(s, [])])
    rename(moves)
    if moves:
        log("  Neue Börsenkürzel: " + ", ".join(f"{a} → {b}" for a, b in moves.items()))
    return moves


# --------------------------------------------------------------- new number ----

def new_numbers(listed: pd.DataFrame, live: list[str]) -> dict[str, str]:
    """Same share, other SEC number. If the ticker went to another company, the price jumps or trading pauses."""
    known = _csv(sec_events.CIK_FILE).groupby("symbol")["cik"].agg(set).to_dict()
    out = {}
    for s, c in zip(listed["symbol"], listed["cik"]):
        if s in known and s in live and c not in known[s]:
            f = db.read_prices(s).iloc[-60:]
            calm = np.abs(np.log(f["close"] / f["close"].shift(1))).max() < np.log(1.3)
            if calm and np.diff(f.index.values).max() <= np.timedelta64(6, "D"):
                out[s] = c
    return out


def follow_numbers(listed: pd.DataFrame, live: list[str], log=print) -> dict[str, str]:
    found = new_numbers(listed, live)
    if found:
        d = _csv(sec_events.CIK_FILE)
        first = pd.DataFrame({"symbol": list(found), "cik": list(found.values()), "valid_from": "", "valid_to": "", "joint": ""})
        d = pd.concat([first, d]).sort_values("symbol", kind="stable")                # today's number comes first
        db.save(d, sec_events.CIK_FILE)
        _reports(list(found), pd.Timestamp.now() - pd.Timedelta(days=370))
        log("  Neue SEC-Nummern: " + ", ".join(found))
    return found


def _reports(symbols: list[str], since: pd.Timestamp) -> None:
    new = sec_events.fetch_recent(symbols, since)
    if len(new):
        sec_events.append_live(new)
    fundamentals.update(symbols, _csv(sec_events.CIK_FILE))


# -------------------------------------------------------------- new company ----

def _profile(http: requests.Session, cik: str) -> dict | None:
    """Name and industry of a company that has reported results in the last year; funds and foreign issuers do not."""
    try:
        r = http.get(f"https://data.sec.gov/submissions/CIK{cik}.json", timeout=20)
        r.raise_for_status()
        d = r.json()
        rec = d["filings"]["recent"]
        since = str((pd.Timestamp.now() - pd.Timedelta(days=370)).date())
        if any(f == "8-K" and "2.02" in i and day >= since for f, i, day in zip(rec["form"], rec["items"], rec["filingDate"])):
            return {"name": d["name"], "sic": str(d["sic"])}
    except (requests.RequestException, KeyError, ValueError):
        pass
    finally:
        time.sleep(0.12)
    return None


def _sector(sic: str, reg: pd.DataFrame) -> tuple[str, str]:
    """What most companies with the same SEC industry code have."""
    for n in (4, 3, 2):
        d = reg[(reg["sic"].str[:n] == sic[:n]) & (reg["sector"] != "")]
        if len(sic) >= n and len(d):
            return tuple(d.groupby(["sector", "industry"]).size().idxmax())
    return "", ""


def admit_newcomers(listed: pd.DataFrame, activity: pd.DataFrame, live: list[str], filers: set[str], log=print) -> list[str]:
    """Take in companies that have become one of the 2,000 most traded, with their history.

    `filers`: numbers that have just filed an 8-K. Every company does so with its quarterly results,
    and only a company with results can be bought, so nobody has to look through all 10,000 tickers.
    """
    reg, numbers = us_universe.registry(), _numbers()
    ours = {c for s in live for c in numbers.get(s, [])}
    d = listed[listed["cik"].isin(filers - ours) & ~listed["symbol"].isin(live) & listed["symbol"].str.fullmatch(SHARE)]
    if d.empty:
        return []
    since = (pd.Timestamp.now() - pd.Timedelta(days=100)).strftime("%Y-%m-%d")
    got = prices.download_batch(d["symbol"].tolist(), start=since, retries=1)
    enough = activity["adv"].nlargest(refresh.MOST_TRADED).min()
    big = [s for s, f in got.items() if len(f) >= 15 and float((f["close"] * f["volume"]).tail(63).mean()) >= enough]
    rows = []
    with requests.Session() as http:
        http.headers.update(sec_events.USER_AGENT)
        for s, c in d.set_index("symbol")["cik"][big].items():
            p = _profile(http, c)
            if p:
                rows.append({"symbol": s, "source": "yahoo", "cik": c, **p, **dict(zip(("sector", "industry"), _sector(p["sic"], reg)))})
    rows = [r for r in rows if r["sector"]]
    new = [r["symbol"] for r in rows]
    if not new:
        return []
    _make_room([r["symbol"] for r in rows if reg["cik"].get(r["symbol"]) != r["cik"]])      # unless it only came back
    prices.download_and_cache(new)
    old = _csv(sec_events.CIK_FILE)
    first = pd.DataFrame({"symbol": new, "cik": [r["cik"] for r in rows], "valid_from": "", "valid_to": "", "joint": ""})
    db.save(pd.concat([first, old]).drop_duplicates(["symbol", "cik"]).sort_values("symbol", kind="stable"), sec_events.CIK_FILE)
    _reports(new, pd.Timestamp("2011-01-01"))
    reg = _csv(us_universe.REGISTRY)
    db.save(pd.concat([reg[~reg["symbol"].isin(new)], pd.DataFrame(rows)[reg.columns]]).sort_values("symbol"), us_universe.REGISTRY)
    log(f"  Neu aufgenommen: {len(new)} Firmen ({', '.join(new[:12])}{' …' if len(new) > 12 else ''})")
    return new


# --------------------------------------------------------------------- all ----

def wake_up(listed: pd.DataFrame, live: list[str]) -> list[str]:
    """Shares that are still listed but got no prices for weeks, for example after a gap at Yahoo: ask once more."""
    owner, numbers = dict(zip(listed["symbol"], listed["cik"])), _numbers()
    asleep = [s for s in us_universe.registry().index.difference(live) if owner.get(s) in numbers.get(s, [])]
    return prices.refresh(asleep) if asleep else []


def update(log=print) -> None:
    """Compare the register with the SEC's list of today's tickers."""
    names.update()
    now, state = pd.Timestamp.now(tz="UTC"), refresh.read_state()
    since = max(pd.Timestamp(state.get("listings", now - pd.Timedelta(days=9))), now - pd.Timedelta(days=100))
    listed = _csv(names.TABLE)
    a = refresh.activity()
    live = lambda d: d.index[d["last"] >= d["last"].max() - pd.Timedelta(days=25)].tolist()
    if follow_tickers(listed, live(a), log):
        a = refresh.activity()
    follow_numbers(listed, live(a), log)
    if wake_up(listed, live(a)):
        a = refresh.activity()
    admit_newcomers(listed, a, live(a), news_live.recent_filers(("8-K",), since), log)
    refresh.write_state(listings=now.isoformat())


def follow_account(before: pd.DataFrame, log=print) -> None:
    """After a rebuild: a company in a paper account may be called differently now. `before` = the old register."""
    now = us_universe.registry()
    ids = now.reset_index().drop_duplicates("cik").set_index("cik")["symbol"]
    moves = {s: ids[before.at[s, "cik"]] for s in sorted({x for own in strategies.accounts() for x in paper.symbols(own.account)})
             if s in before.index and (s not in now.index or now.at[s, "cik"] != before.at[s, "cik"]) and before.at[s, "cik"] in ids.index}
    for own in strategies.accounts():
        paper.rename(moves, own.account)
    if moves:
        log("  In den Übungskonten umbenannt: " + ", ".join(f"{a} → {b}" for a, b in moves.items()))
