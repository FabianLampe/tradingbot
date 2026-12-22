"""The evening booking with invented price files: gaps, halts, splits, missed days."""
import numpy as np
import pandas as pd
import pytest

from src.data import calendar
from src.portfolio import settings
from src.portfolio.builder import Costs, Rules
from src.runtime import daily, paper

DAYS = pd.DatetimeIndex(["2026-03-02", "2026-03-03", "2026-03-04", "2026-03-05", "2026-03-06"])


def frame(open_, close, days=DAYS, adj=1.0):
    o, c = np.asarray(open_, float), np.asarray(close, float)
    return pd.DataFrame({"open": o, "high": np.fmax(o, c), "low": np.fmin(o, c), "close": c, "adj_close": c * adj,
                         "volume": 1e8}, index=days).dropna()


@pytest.fixture
def world(monkeypatch, tmp_path):
    files = {"SPY": frame([500, 500, 505, 505, 505], [500, 505, 505, 505, 505])}
    monkeypatch.setattr(daily.db, "read_prices", lambda s: files[s] if s in files else (_ for _ in ()).throw(FileNotFoundError(s)))
    monkeypatch.setattr(daily, "_rate", lambda day: 0.0)
    monkeypatch.setattr(calendar, "last_session", lambda now=None: DAYS[-1])
    free = Costs(fin_long=0, fin_short=0, etf_fee=0, lev_fee_2x=0, lev_fee_3x=0, index_bps=0, spread_mult=0)
    monkeypatch.setattr(settings, "load", lambda: settings.Settings(Rules(), free, None, 1000.0))
    return files, tmp_path / "p.sqlite"


def order(symbol, value, ref_day="2026-03-02"):
    return {"symbol": symbol, "action": "Kaufen", "value": value, "ref_day": ref_day, "ref_price": 100.0}


def test_missed_days_are_booked_one_after_the_other(world):
    files, db = world
    files["A"] = frame([100, 102, 104, 106, 108], [100, 103, 105, 107, 110])
    paper.place_orders("2026-03-03", [order("A", 200.0)], "vorher", db)
    assert daily.settle(lambda m: None, db) == 4
    log = paper.table("account", db)
    assert log["day"].tolist() == [str(d.date()) for d in DAYS[1:]]
    # two shares fixed at 100, bought at 102, worth 110 at the end
    assert log["equity"].iloc[-1] == pytest.approx(1000 + 2 * (110 - 102))
    assert daily.settle(lambda m: None, db) == 0                     # nothing is booked twice


def test_a_halted_share_keeps_its_value_and_catches_up_later(world):
    files, db = world
    files["H"] = frame([100, 100, np.nan, np.nan, 80], [100, 100, np.nan, np.nan, 90])
    paper.place_orders("2026-03-03", [order("H", -300.0)], "vorher", db)
    daily.settle(lambda m: None, db)
    log = paper.table("account", db)
    assert log["equity"].tolist() == pytest.approx([1000, 1000, 1000, 1030])       # 3 shares short, 100 -> 90
    assert paper.load_state(db).marks["H"] == "2026-03-06"


def test_a_split_between_two_bookings_changes_nothing(world, monkeypatch):
    files, db = world
    files["S"] = frame([100, 100, 100], [100, 100, 104], DAYS[:3])
    paper.place_orders("2026-03-03", [order("S", 400.0)], "vorher", db)
    monkeypatch.setattr(calendar, "last_session", lambda now=None: DAYS[2])
    daily.settle(lambda m: None, db)
    assert paper.load_state(db).equity == pytest.approx(1016)
    files["S"] = frame([10, 10, 10, 10.4, 10.4], [10, 10, 10.4, 10.4, 10.4])       # 10:1, whole history restated
    monkeypatch.setattr(calendar, "last_session", lambda now=None: DAYS[-1])
    daily.settle(lambda m: None, db)
    assert paper.load_state(db).equity == pytest.approx(1016)


def test_plan_made_a_day_earlier_keeps_its_number_of_shares(world):
    files, db = world
    files["A"] = frame([100, 110, 120, 120, 120], [100, 110, 120, 120, 120])
    paper.place_orders("2026-03-04", [order("A", 100.0, "2026-03-02")], "vorher", db)      # one share at 100
    daily.settle(lambda m: None, db)
    assert paper.load_state(db).positions["A"] == pytest.approx(120)


def test_a_vanished_company_is_paid_out(world, monkeypatch):
    files, db = world
    many = calendar.trading_days("2026-03-02", "2026-03-20")
    files["SPY"] = frame([500] * len(many), [500] * len(many), many)
    files["G"] = frame([50, 50], [50, 50], many[:2])
    monkeypatch.setattr(calendar, "last_session", lambda now=None: many[-1])
    paper.place_orders("2026-03-03", [order("G", 100.0)], "vorher", db)
    daily.settle(lambda m: None, db)
    s = paper.load_state(db)
    assert "G" not in s.positions and s.equity == pytest.approx(1000)
    assert paper.table("trades", db)["closed"].notna().all()


def test_orders_in_the_market_are_never_replaced(world):
    files, db = world
    paper.place_orders("2026-03-03", [order("A", 200.0)], "vorläufig", db)
    paper.place_orders("2026-03-03", [order("A", 100.0)], "morgens", db)                # same auction: allowed
    assert paper.open_orders(db)["value"].tolist() == [100.0]
    before, after = pd.Timestamp("2026-03-03 09:20", tz=calendar.NY), pd.Timestamp("2026-03-03 11:00", tz=calendar.NY)
    assert daily.in_market(db, before) is None
    assert daily.in_market(db, after) == pd.Timestamp("2026-03-03")
    with pytest.raises(RuntimeError, match="nicht abgerechnet"):
        paper.place_orders("2026-03-04", [order("A", 50.0)], "mittags", db)
    assert paper.open_orders(db)["trade_day"].tolist() == ["2026-03-03"]


@pytest.mark.parametrize("now, want, text", [
    (0, 10, "Kaufen"), (0, -10, "Leerverkaufen"), (10, 0, "Verkaufen"), (-10, 0, "Zurückkaufen"),
    (10, 15, "Aufstocken"), (10, 5, "Verkleinern"), (-10, -15, "Leerverkauf aufstocken"),
    (-10, -5, "Leerverkauf verkleinern"), (10, -5, "Drehen auf Leerverkauf")])
def test_order_names(now, want, text):
    assert daily._action(now, want) == text
