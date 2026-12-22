"""New tickers, new SEC numbers and new companies between two rebuilds of the history."""
import json

import numpy as np
import pandas as pd
import pytest

from src.data import listings, universe, us_universe
from src.portfolio import strategies
from src.runtime import paper
from src.storage import db

DAYS = pd.bdate_range("2026-08-03", periods=80, name="date")


def series(seed: int, level: float = 20.0, days: pd.DatetimeIndex = DAYS) -> pd.DataFrame:
    c = level * np.exp(np.cumsum(np.random.default_rng(seed).normal(0, 0.02, len(days))))
    return pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "adj_close": c, "volume": 1e6}, index=days)


@pytest.fixture
def world(monkeypatch, tmp_path):
    """OLDT (number 1) has become NEWT; years ago NEWT was another company (number 9). KEEP stays as it is."""
    monkeypatch.setattr(db, "PRICES_DIR", tmp_path)
    monkeypatch.setattr(universe, "TICKERS", tmp_path / "tickers.csv")
    monkeypatch.setattr(us_universe, "REGISTRY", tmp_path / "us.csv")
    monkeypatch.setattr(listings.sec_events, "CIK_FILE", tmp_path / "cik.csv")
    monkeypatch.setattr(listings.sec_events, "EVENTS", tmp_path / "events.parquet")
    monkeypatch.setattr(listings, "TABLES", {tmp_path / "events.parquet": ["symbol", "accession_no", "item"]})
    monkeypatch.setattr(listings, "LISTS", {tmp_path / "cik.csv": ["symbol", "cik"]})
    pd.DataFrame([["OLDT", "yahoo", "1", "Old Name", "10", "Tech", "Chips"], ["NEWT", "fnspid", "9", "Someone Else", "10", "Tech", "Chips"],
                  ["KEEP", "yahoo", "2", "Keep Inc", "20", "Energy", "Oil"]],
                 columns=["symbol", "source", "cik", "name", "sic", "sector", "industry"]).to_csv(tmp_path / "us.csv", index=False)
    pd.DataFrame([["OLDT", "1", "", "", ""], ["NEWT", "9", "", "", ""], ["KEEP", "2", "", "", ""]],
                 columns=["symbol", "cik", "valid_from", "valid_to", "joint"]).to_csv(tmp_path / "cik.csv", index=False)
    pd.DataFrame([["KEEP", "OTHER", "", "2015-01-01"], ["KEEP", "KEEP", "2015-01-02", ""]],
                 columns=["ticker", "symbol", "since", "until"]).to_csv(tmp_path / "tickers.csv", index=False)
    pd.DataFrame({"symbol": ["OLDT", "NEWT", "KEEP"], "accession_no": ["a", "b", "c"], "item": "2.02"}).to_parquet(tmp_path / "events.parquet")
    for s, f in {"OLDT": series(1), "KEEP": series(2), "NEWT": series(3, days=pd.bdate_range("2015-01-01", periods=80, name="date"))}.items():
        db.write_prices(s, f)
    return tmp_path


LISTED = pd.DataFrame([["NEWT", "New Name", "1"], ["KEEP", "Keep Inc", "2"]], columns=["symbol", "name", "cik"])


def test_a_new_ticker_is_accepted_only_if_the_prices_agree(world):
    live = ["OLDT", "KEEP"]
    assert listings.new_tickers(LISTED, live, lambda s, start: {"NEWT": series(1)}) == {"OLDT": "NEWT"}
    assert listings.new_tickers(LISTED, live, lambda s, start: {"NEWT": series(5)}) == {}               # another share
    later = series(1, days=pd.bdate_range(DAYS[-1] + pd.Timedelta(days=1), periods=3))
    later["close"] = db.read_prices("OLDT")["close"].iloc[-1] * 1.02
    assert listings.new_tickers(LISTED, live, lambda s, start: {"NEWT": later}) == {"OLDT": "NEWT"}      # goes on seamlessly


def test_a_company_is_renamed_everywhere_and_the_earlier_owner_makes_room(world, monkeypatch):
    with paper.connect(strategies.BOT.account) as c:
        c.execute("INSERT INTO account (day, equity, benchmark, positions_json, marks_json) VALUES ('2026-11-20', 1000, 1, ?, ?)",
                  (json.dumps({"OLDT": 20.0, "KEEP": -10.0, "INDEX": 5.0}), json.dumps({"OLDT": "2026-11-20"})))
        c.execute("INSERT INTO trades (symbol, side, opened, invested) VALUES ('OLDT', 'kauf', '2026-11-01', 20)")
    paper.place_orders("2026-11-23", [{"symbol": "OLDT", "action": "Verkaufen", "value": -20.0}], "2026-11-20T22:00", strategies.BOT.account)
    monkeypatch.setattr(listings, "new_tickers", lambda listed, live: {"OLDT": "NEWT"})
    then = db.read_prices("OLDT")
    listings.follow_tickers(LISTED, ["OLDT", "KEEP"], log=lambda m: None)

    reg = us_universe.registry()
    assert reg["cik"].to_dict() == {"KEEP": "2", "NEWT": "1", "NEWT.OLD": "9"}
    assert not db.price_path("OLDT").exists()
    pd.testing.assert_frame_equal(db.read_prices("NEWT"), then, check_freq=False)
    assert db.read_prices("NEWT.OLD").index[0].year == 2015
    events = pd.read_parquet(world / "events.parquet").set_index("accession_no")["symbol"].to_dict()
    assert events == {"a": "NEWT", "b": "NEWT.OLD", "c": "KEEP"}
    db_, state = strategies.BOT.account, paper.load_state(strategies.BOT.account)
    assert state.positions == {"KEEP": -10.0, "INDEX": 5.0, "NEWT": 20.0} and state.marks == {"NEWT": "2026-11-20"}
    assert paper.open_orders(db_)["symbol"].tolist() == ["NEWT"] and paper.symbols(db_) == {"NEWT", "KEEP"}
    assert paper.table("trades", db_)["symbol"].tolist() == ["NEWT"]
    # headlines of every age find the right company
    universe._read_tickers.cache_clear()
    assert [universe.series_id("NEWT", d) for d in ("2015-02-02", "2026-12-01")] == ["NEWT.OLD", "NEWT"]
    assert universe.series_id("OLDT", "2026-10-01") == "NEWT"
    assert [universe.series_id("KEEP", d) for d in ("2014-06-02", "2026-06-01")] == ["OTHER", "KEEP"]      # nobody else is touched


def test_a_ticker_that_passes_from_one_company_to_the_next(world, monkeypatch):
    """KEEP becomes MOVED, and on the same weekend OLDT takes the free ticker KEEP."""
    monkeypatch.setattr(listings, "new_tickers", lambda listed, live: {"OLDT": "KEEP", "KEEP": "MOVED"})
    one, two = db.read_prices("OLDT"), db.read_prices("KEEP")
    with paper.connect(strategies.BOT.account) as c:
        c.execute("INSERT INTO account (day, equity, benchmark, positions_json, marks_json) VALUES ('2026-11-20', 1000, 1, ?, ?)",
                  (json.dumps({"OLDT": 20.0, "KEEP": -10.0}), json.dumps({"OLDT": "2026-11-19", "KEEP": "2026-11-20"})))
    paper.place_orders("2026-11-23", [{"symbol": "OLDT", "action": "Verkaufen", "value": -20.0},
                                      {"symbol": "KEEP", "action": "Eindecken", "value": 10.0}], "2026-11-20T22:00", strategies.BOT.account)
    listings.follow_tickers(LISTED, ["OLDT", "KEEP"], log=lambda m: None)
    assert us_universe.registry()["cik"].to_dict() == {"KEEP": "1", "MOVED": "2", "NEWT": "9"}
    pd.testing.assert_frame_equal(db.read_prices("KEEP"), one, check_freq=False)
    pd.testing.assert_frame_equal(db.read_prices("MOVED"), two, check_freq=False)
    state = paper.load_state(strategies.BOT.account)
    assert state.positions == {"KEEP": 20.0, "MOVED": -10.0} and state.marks == {"KEEP": "2026-11-19", "MOVED": "2026-11-20"}
    assert paper.open_orders(strategies.BOT.account).set_index("symbol")["value"].to_dict() == {"KEEP": -20.0, "MOVED": 10.0}
    events = pd.read_parquet(world / "events.parquet").set_index("accession_no")["symbol"].to_dict()
    assert events == {"a": "KEEP", "b": "NEWT", "c": "MOVED"}
    universe._read_tickers.cache_clear()
    assert [universe.series_id("KEEP", d) for d in ("2014-06-02", "2026-06-01", "2026-12-01")] == ["OTHER", "MOVED", "KEEP"]


def test_an_earlier_owner_never_overwrites_another_one(world):
    reg = listings._csv(us_universe.REGISTRY)
    db.save(pd.concat([reg, reg.tail(1).assign(symbol="NEWT.OLD", cik="8")]), us_universe.REGISTRY)
    listings._make_room(["NEWT", "UNKNOWN"])
    assert us_universe.registry()["cik"].to_dict() == {"KEEP": "2", "NEWT.OLD": "8", "NEWT.OLD.OLD": "9", "OLDT": "1"}


def test_a_share_listed_under_both_tickers_becomes_one(world):
    reg = listings._csv(us_universe.REGISTRY)
    reg.loc[reg["symbol"] == "NEWT", ["cik", "source"]] = ["1", "yahoo"]
    db.save(reg, us_universe.REGISTRY)
    db.write_prices("NEWT", series(1))
    listings.rename({"OLDT": "NEWT"})
    assert us_universe.registry().index.tolist() == ["KEEP", "NEWT"] and len(db.read_prices("NEWT")) == 80
    listings.rename({"OLDT": "NEWT"})                                            # repeated after an interruption
    assert us_universe.registry().index.tolist() == ["KEEP", "NEWT"]


def test_a_change_of_ticker_survives_a_power_cut(world, monkeypatch):
    then, save = db.read_prices("OLDT"), db.save

    def power_cut(d, path, **kw):
        if path == us_universe.REGISTRY:
            raise OSError("Strom weg")
        save(d, path, **kw)

    monkeypatch.setattr(db, "save", power_cut)
    with pytest.raises(OSError):
        listings.rename({"OLDT": "FRESH"})
    monkeypatch.setattr(db, "save", save)
    assert "OLDT" in us_universe.registry().index and db.price_path("OLDT").exists()          # the next run finds it again
    tickers = listings._csv(universe.TICKERS)
    listings.rename({"OLDT": "FRESH"})
    assert "FRESH" in us_universe.registry().index and not db.price_path("OLDT").exists()
    pd.testing.assert_frame_equal(db.read_prices("FRESH"), then, check_freq=False)
    pd.testing.assert_frame_equal(listings._csv(universe.TICKERS), tickers)                   # nothing is noted twice


def test_a_new_number_is_taken_over_unless_the_ticker_went_to_somebody_else(world):
    listed = pd.DataFrame([["OLDT", "Old Holding", "7"], ["KEEP", "Keep Inc", "2"]], columns=["symbol", "name", "cik"])
    assert listings.new_numbers(listed, ["OLDT", "KEEP"]) == {"OLDT": "7"}
    f = db.read_prices("OLDT")
    f.loc[f.index[-10:], "close"] *= 3                                           # another company, another price
    db.write_prices("OLDT", f)
    assert listings.new_numbers(listed, ["OLDT", "KEEP"]) == {}


def test_every_paper_account_follows_a_rebuilt_register(world):
    before = us_universe.registry()
    for s in strategies.ALL:
        paper.place_orders("2026-11-23", [{"symbol": "OLDT", "action": "Kaufen", "value": 20.0}], "2026-11-20T22:00", s.account)
    db.save(listings._csv(us_universe.REGISTRY).replace({"symbol": {"OLDT": "FRESH"}}), us_universe.REGISTRY)
    listings.follow_account(before, log=lambda m: None)
    assert [paper.open_orders(s.account)["symbol"].tolist() for s in strategies.ALL] == [["FRESH"]] * len(strategies.ALL)


def test_the_industry_code_tells_the_sector():
    reg = pd.DataFrame({"sic": ["3674", "3674", "3674", "1311"], "sector": ["Technology", "Technology", "Energy", "Energy"],
                        "industry": ["Chips", "Chips", "Solar", "Oil"]})
    assert listings._sector("3674", reg) == ("Technology", "Chips")
    assert listings._sector("1381", reg) == ("Energy", "Oil")                      # only the first two digits agree
    assert listings._sector("9999", reg) == ("", "")
