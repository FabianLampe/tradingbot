"""Which company is behind a ticker and a price series?"""
import numpy as np
import pandas as pd
import pytest

from src.data import news_archive, sec_events, universe, us_universe
from src.storage import db

DAYS = pd.bdate_range("2012-01-02", "2019-12-30", name="date")
NOBODY = pd.DataFrame({"tk": [], "cik": [], "year": [], "n": [], "first": [], "last": []})


def reports(seed: int, first: str = "2012-01-01", last: str = "2020-01-01") -> tuple[np.ndarray, np.ndarray]:
    """Four results a year on own days, always in the same weeks as everybody else's."""
    quarter = pd.date_range("2012-02-01", "2019-12-01", freq="91D")
    d = quarter + pd.to_timedelta(np.random.default_rng(seed).integers(0, 20, len(quarter)), "D")
    d = DAYS[DAYS.searchsorted(d)]
    d = d[(d >= first) & (d < last)]
    return d.to_numpy().astype("datetime64[D]"), np.ones(len(d), bool)


def share(seed: int, own: tuple[np.ndarray, np.ndarray], price: float = 40.0, volume: float = 1e6) -> pd.DataFrame:
    """A share that reacts to its own reports."""
    r = np.random.default_rng(1000 + seed)
    hit = np.isin(DAYS.to_numpy().astype("datetime64[D]"), own[0])
    ret = r.normal(0, 0.012, len(DAYS)) + hit * r.choice([-1, 1], len(DAYS)) * 0.06
    c = price * np.exp(np.cumsum(ret))
    v = volume * np.exp(r.normal(0, 0.3, len(DAYS)) + hit * 1.2)
    return pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "adj_close": c, "volume": v}, index=DAYS)


def test_a_share_moves_on_the_reports_of_its_own_company_only():
    a, b = reports(1), reports(2)
    f = share(1, a)
    score = [us_universe.evidence(f.index.values, f["close"].to_numpy(), f["volume"].to_numpy(), *x) for x in (a, b)]
    assert score[0] > 5 and score[1] < us_universe.CERTAIN


def test_the_owner_of_a_vanished_ticker_is_found_by_its_reports():
    used = pd.DataFrame({"tk": ["XYZW"] * 2, "cik": ["A", "B"], "year": [2018, 2018], "n": [9, 9], "first": ["2018-01-01"] * 2,
                         "last": ["2018-12-01"] * 2})
    who = us_universe.Identities({}, used, {"A": reports(1), "B": reports(2)})
    assert who.number("XYZW", share(1, reports(1))) == "A"
    assert who.number("XYZW", share(2, reports(2))) == "B"
    assert who.number("XYZW", share(3, reports(3))) is None                       # neither of the two


def test_a_file_with_two_owners_is_taken_apart():
    old, new = share(1, reports(1)), share(2, reports(2), price=9.0)
    cut = us_universe.FNSPID_JOINTS[0]
    f = pd.concat([old[old.index < cut], new[new.index >= cut]])
    used = pd.DataFrame({"tk": ["XYZW"] * 2, "cik": ["A", "B"], "year": [2014, 2018], "n": [9, 9], "first": ["2014-01-01", "2018-01-01"],
                         "last": ["2014-12-01", "2018-12-01"]})
    who = us_universe.Identities({}, used, {"A": reports(1, last="2015-01-01"), "B": reports(2, first="2015-01-01")})
    found = us_universe.sort_by_owner("XYZW", f, None, who)
    assert {s: n for s, (n, _) in found.items()} == {"XYZW": "B", "XYZW.OLD": "A"}
    assert found["XYZW.OLD"][1].index[-1] < cut <= found["XYZW"][1].index[0]


def _claim(**series: pd.DataFrame) -> dict[str, pd.DataFrame]:
    for f in series.values():
        f.attrs["cik"] = "A"
    return series


def test_a_bond_or_fund_does_not_pass_as_the_company():
    who = us_universe.Identities({}, NOBODY, {"A": reports(1)})
    wrong, renamed = us_universe._same_claim(_claim(COMP=share(1, reports(1)), FUND=share(5, reports(5))), who)
    assert wrong == {"FUND"} and not renamed
    twin = share(1, reports(1))
    twin["close"] *= 1.02                                                         # a second class of the same share
    assert us_universe._same_claim(_claim(COMP=share(1, reports(1)), COMPB=twin), who) == (set(), {})


def test_a_company_that_buys_a_famous_ticker_keeps_its_own_past():
    """Gold.com trades as GOLD since 2026; before, GOLD was Barrick and Gold.com was AMRK."""
    own, day = share(1, reports(1)), DAYS[-40]
    foreign = share(7, reports(7), price=17.0)
    now = pd.concat([foreign[foreign.index < day], own[own.index >= day]])
    who = us_universe.Identities({}, NOBODY, {"A": reports(1)})
    assert us_universe._same_claim(_claim(AMRK=own[own.index < day], GOLD=now), who) == (set(), {"GOLD": "AMRK"})


def test_a_reused_ticker_never_gets_the_accounts_of_its_former_owner(monkeypatch):
    archive = {"GOOGL": "1", "DIS": "2", "MSTR": "3"}
    today = {"GOOGL": "1", "GOOG": "1", "DIS": "2", "SE": "7", "STRC": "3", "MSTR": "3"}
    used = pd.DataFrame({"tk": ["SE", "GOOG"], "cik": ["99", "1"], "year": [2016, 2020], "n": [40, 9]})
    monkeypatch.setattr(sec_events, "current_cik_table", lambda: archive)
    monkeypatch.setattr(sec_events, "official_cik_table", lambda: today)
    n = us_universe.numbers_today({"GOOGL", "GOOG", "DIS", "SE", "STRC"}, used)
    assert n["GOOG"] == n["GOOGL"] == "1"                        # second share class, same company
    assert n["DIS"] == "2"
    assert "SE" not in n                                         # a foreign company took over the ticker
    assert "STRC" not in n                                       # a preferred share is not a company


def test_a_number_counts_only_while_it_belonged_to_the_share(monkeypatch):
    monkeypatch.setitem(sec_events.BEFORE, "NEWCO", ["11@..2016-11-01", "12@2010-01-01"])
    assert sec_events.numbers("NEWCO", sec_events.BEFORE) == [("0000000011", "", "2016-11-01"), ("0000000012", "2010-01-01", "")]
    d = pd.DataFrame({"valid_from": ["", "2016-11-01"], "valid_to": ["2016-11-01", ""]})
    for tz in (None, "UTC"):
        assert sec_events.in_force(d, pd.Series(pd.to_datetime(["2016-10-31"] * 2)).dt.tz_localize(tz)).tolist() == [True, False]
        assert sec_events.in_force(d, pd.Series(pd.to_datetime(["2016-11-01"] * 2)).dt.tz_localize(tz)).tolist() == [False, True]


@pytest.fixture
def tickers(tmp_path, monkeypatch):
    path = tmp_path / "tickers.csv"
    path.write_text("ticker,symbol,since,until\n"
                    "BBBY,BBBY.OLD,2011-12-23,2023-02-14\nBBBY,NXH,2011-12-23,2026-09-08\n"
                    "COHR,COHR.OLD,2011-12-23,2022-05-11\nCOHR,COHR,2022-05-12,\nIIVI,COHR,2011-12-23,2022-10-02\n"
                    "FB,META,2011-12-23,2022-06-08\nXL,SPRU,2020-12-22,2022-11-14\n", encoding="utf-8")
    monkeypatch.setattr(universe, "TICKERS", path)


@pytest.mark.parametrize("ticker, day, series", [
    ("BBBY", "2019-01-07", "BBBY.OLD"), ("BBBY", "2025-10-06", "NXH"),            # Bed Bath, then Overstock
    ("COHR", "2020-01-06", "COHR.OLD"), ("COHR", "2024-01-08", "COHR"), ("IIVI", "2020-01-06", "COHR"),
    ("FB", "2015-01-05", "META"), ("FB", "2022-06-20", "META"),                   # index lists follow a few days late
    ("XL", "2015-01-05", "XL-OLD"),                                               # an insurer nobody has prices for
    ("DOW", "2015-01-05", "DD"), ("AAPL", "2015-01-05", "AAPL")])
def test_a_ticker_means_the_company_of_that_day(tickers, ticker, day, series):
    assert universe.series_id(ticker, day, grace_days=60) == series


def test_old_headlines_go_to_the_company_they_were_written_about(tickers):
    sym = pd.Series(["IIVI", "COHR", "COHR", "bbby", "AAPL", "ZZZ"], index=[3, 5, 7, 9, 11, 13])
    day = pd.Series(pd.to_datetime(["2020-01-06", "2020-01-06", "2024-01-08", "2019-01-07", "2024-01-08", "2024-01-08"]), index=sym.index)
    out = news_archive._map_symbols(sym, day, {"COHR", "COHR.OLD", "BBBY.OLD", "NXH", "AAPL"})
    assert out.tolist()[:5] == ["COHR", "COHR.OLD", "COHR", "BBBY.OLD", "AAPL"] and pd.isna(out.iloc[5])


def test_prices_of_the_former_owner_of_a_ticker_are_never_read(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "PRICES_DIR", tmp_path)
    monkeypatch.setitem(db.SINCE, "TAKEN", "2015-01-05")
    db.write_prices("TAKEN", share(1, reports(1)))
    assert db.read_prices("TAKEN").index[0] == pd.Timestamp("2015-01-05")
