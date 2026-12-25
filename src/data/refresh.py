"""Brings all data up to date before a decision: prices, news, filings, accounts, insiders, short sales.

A missing news source is reported but does not stop the bot. Missing prices do:
deciding on old prices would be worse than not deciding at all.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

import config
from src.data import calendar, fundamentals, insiders, macro, news_live, prices, sec_events, short_interest, us_universe
from src.features.text_encoder import encode_missing
from src.german import number, percent
from src.storage import db

STATE = config.META_DIR / "refresh.json"
MOST_TRADED = 2000          # 1,500 are tradable; the rest are candidates for the next review
FUNDS = ["SPY", "QQQ", "GLD", "IBIT"]           # the two indexes, gold and Bitcoin


def read_state() -> dict:
    """When which source was last looked through."""
    return json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}


def write_state(**done: str) -> None:
    db.save_text(json.dumps(read_state() | done), STATE)


def activity() -> pd.DataFrame:
    """Per company: day of the last stored price and traded value of the last quarter."""
    reg = us_universe.registry()
    reg = reg[(reg["cik"] != "") & (reg["sector"] != "")]

    def one(s: str):
        try:
            d = db.read_prices(s)
        except FileNotFoundError:
            return s, pd.NaT, 0.0
        x = d.iloc[-63:]
        return s, d.index.max(), float((x["close"] * x["volume"]).mean())

    with ThreadPoolExecutor(12) as pool:
        return pd.DataFrame(pool.map(one, reg.index), columns=["symbol", "last", "adv"]).set_index("symbol")


def live_symbols(everything: bool = False, extra: tuple[str, ...] = ()) -> list[str]:
    """Companies that still trade: the most traded ones, or all of them."""
    a = activity()
    a = a[a["last"] >= a["last"].max() - pd.Timedelta(days=25)].sort_values("adv", ascending=False)
    chosen = a.index.tolist() if everything else a.index[:MOST_TRADED].tolist()
    return list(dict.fromkeys([*chosen, *(s for s in extra if s in a.index)]))


def missing_days(stored: dict[str, pd.DatetimeIndex], want: pd.Timestamp) -> list[pd.Timestamp]:
    """Trading days of the last two weeks without a price of SPY or of more than 10 % of the shares.

    `stored` holds the days with a price per symbol. Shares that started later are not counted.
    """
    out = []
    for day in calendar.trading_days(want - pd.Timedelta(days=14), want):
        there = [day in d for d in stored.values() if len(d) and d[0] <= day]
        if day not in stored.get("SPY", []) or sum(there) < 0.90 * len(there):
            out.append(day)
    return out


def update_prices(symbols: list[str], log=print) -> None:
    """Fetch prices and make sure that they really are up to date."""
    prices.refresh(FUNDS + symbols)
    want = calendar.last_session()
    last = {s: db.read_prices(s).index.max() for s in FUNDS + symbols if db.price_path(s).exists()}
    old = [s for s, d in last.items() if d < want]
    if 0 < len(old) <= 0.5 * len(last):                     # a second try for the gaps
        prices.refresh(old)
        old = [s for s in old if db.read_prices(s).index.max() < want]
    share = 1 - len(old) / max(len(last), 1)
    log(f"  Kurse: {number(len(last))} Aktien, {percent(share, sign=False)} auf dem Stand vom {want:%d.%m.%Y}")
    if "SPY" in old or share < 0.90:
        raise RuntimeError(f"Kurse vom {want:%d.%m.%Y} fehlen (SPY oder mehr als 10 % der Aktien)")
    gaps = missing_days({s: db.read_prices(s).index for s in last}, want)
    if gaps:                                                # settling or deciding across a hole would give wrong results
        raise RuntimeError(f"Kurse vom {', '.join(f'{d:%d.%m.%Y}' for d in gaps)} fehlen bei Yahoo, es wird nichts abgerechnet")


def update_macro(log=print) -> None:
    d = macro.fetch_panel()
    if d.empty or "m_us3m" not in d:
        raise RuntimeError("kein Geldmarktzins")
    db.save(d, config.MACRO_DIR / "fred_panel.parquet", index=True)
    log(f"  Geldmarktzins: {number(d['m_us3m'].dropna().iloc[-1], 2)} %")


def update_accounts(log=print) -> None:
    """New quarterly and annual accounts of companies that filed since the last run."""
    now = pd.Timestamp.now(tz="UTC")
    since = pd.Timestamp(read_state().get("accounts") or fundamentals.load()["filed"].max().tz_localize("UTC"))
    since = max(since - pd.Timedelta(days=2), now - pd.Timedelta(days=100))
    ciks = pd.read_csv(sec_events.CIK_FILE, dtype=str, keep_default_na=False).drop_duplicates("symbol")
    todo = ciks.loc[ciks["cik"].isin(news_live.recent_filers(("10-Q", "10-K"), since)), "symbol"].tolist()
    n = fundamentals.update(todo, ciks)
    write_state(accounts=now.isoformat())
    log(f"  Bilanzen: {len(todo)} Firmen neu gemeldet, {number(n)} neue Werte")


def update_all(held: tuple[str, ...] = (), everything: bool = False, log=print) -> list[str]:
    """Refresh every source; returns warnings in plain German (empty = all fine)."""
    t = time.time()
    symbols = live_symbols(everything, held)
    warnings: list[str] = []

    def attempt(name: str, fn, *args) -> None:
        try:
            fn(*args)
        except Exception as e:  # noqa: BLE001  one broken source must not stop the others
            warnings.append(f"{name}: {type(e).__name__}: {e}")
            log(f"  ! {name} nicht aktualisiert: {e}")

    def market() -> None:                        # yfinance cannot run twice at the same time
        update_prices(symbols, log)
        attempt("Geldmarktzins", update_macro, log)

    def sec() -> None:                           # one after the other: SEC allows 10 requests per second
        attempt("SEC-Meldungen", news_live.update_filings, log)
        attempt("Bilanzen", update_accounts, log)
        attempt("Insiderkäufe", lambda: insiders.update(log=log))

    with ThreadPoolExecutor(4) as pool:
        jobs = [pool.submit(market), pool.submit(sec), pool.submit(attempt, "Leerverkäufe", short_interest.update, log),
                pool.submit(attempt, "Schlagzeilen", news_live.update_headlines, symbols, log)]
        for j in jobs:
            j.result()
    if news_live.LIVE.exists():
        fresh = pd.read_parquet(news_live.LIVE, columns=["title", "fetched_at"])
        fresh = fresh[fresh["fetched_at"] >= pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=10)]
        encode_missing(fresh["title"].tolist(), progress=False)
    log(f"  Daten aktuell nach {time.time() - t:.0f} s")
    return warnings
