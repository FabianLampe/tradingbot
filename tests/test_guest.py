"""The language model as a guest: its orders are checked, written down before the auction and booked like all others."""
import json

import numpy as np
import pandas as pd
import pytest

from src.data import calendar
from src.portfolio import strategies
from src.runtime import daily, guest, paper

DAYS = pd.DatetimeIndex(["2026-03-02", "2026-03-03", "2026-03-04"])


@pytest.fixture
def desk(monkeypatch, tmp_path):
    """Three companies, prices up to 2 March, the next auction is on 3 March."""
    def frame(open_, close):
        o, c = np.asarray(open_, float), np.asarray(close, float)
        return pd.DataFrame({"open": o, "high": np.fmax(o, c), "low": np.fmin(o, c), "close": c, "adj_close": c, "volume": 1e8}, index=DAYS)

    full = {"SPY": frame([500, 500, 505], [500, 505, 505]), "A": frame([100, 100, 110], [100, 110, 110]), "B": frame([50, 50, 50], [50, 45, 45])}
    now = {"day": DAYS[0]}
    monkeypatch.setattr(daily.db, "read_prices", lambda s: full[s][full[s].index <= now["day"]])
    monkeypatch.setattr(daily, "LIVE", tmp_path)
    monkeypatch.setattr(daily, "rate", lambda day: 0.0)
    monkeypatch.setattr(daily, "eur_usd", lambda: 1.0)
    monkeypatch.setattr(calendar, "last_session", lambda at=None: now["day"])
    monkeypatch.setattr(calendar, "next_open", lambda at=None: calendar.next_trading_day(now["day"]))
    pd.DataFrame({"symbol": ["A", "B", "C"], "rank": [1, 2, 3]}).to_parquet(tmp_path / "ranking.parquet")
    daily._read.cache_clear()
    yield now
    daily._read.cache_clear()


def test_its_orders_become_positions_after_the_auction(desk):
    plan = guest.decide({"a": 0.5, "B": -0.2, "ETF3": 0.1}, "Trend", {"A": "steigt seit Wochen"})
    o = paper.open_orders(strategies.SONNET.account).set_index("symbol")
    assert o["value"].to_dict() == {"A": 500.0, "B": -200.0, paper.LEVERED: 100.0} and set(o["trade_day"]) == {"2026-03-03"}
    assert o["reason"].to_dict() == {"A": "steigt seit Wochen", "B": "Trend", paper.LEVERED: "Trend"} and o.at["A", "shares"] == 5
    assert json.loads((daily.LIVE / strategies.SONNET.plan).read_text(encoding="utf-8"))["why"] == "Trend" and plan["orders"] == 3
    with pytest.raises(RuntimeError, match="nicht abgerechnet"):                   # the market is open: too late to change them
        desk["day"] = DAYS[1]
        guest.decide({}, "anders")
    assert daily.settle(strategies.SONNET, lambda m: None) == 1
    state = paper.load_state(strategies.SONNET.account)
    assert state.positions["A"] == pytest.approx(550) and state.positions["B"] == pytest.approx(-180)
    assert guest.decide({"B": -0.1}, "Gewinn mitnehmen")["orders"] == 3             # what is not named is closed
    assert paper.open_orders(strategies.SONNET.account).set_index("symbol")["action"].to_dict() == {
        "A": "Verkaufen", "B": "Leerverkauf verkleinern", paper.LEVERED: "Verkaufen"}


@pytest.mark.parametrize("target, text", [
    ({"XYZ": 0.1}, "unbekannt"), ({"ETF1": -0.1}, "nur gekauft"), ({"A": 1.7}, "zu viel"), ({"A": -1.1}, "zu viel"), ({"A": 1.0, "ETF3": 0.6, "B": -0.5}, "zu viel")])
def test_forbidden_orders_are_refused(desk, target, text):
    with pytest.raises(ValueError, match=text):
        guest.decide(target, "egal")
    assert paper.open_orders(strategies.SONNET.account).empty and not (daily.LIVE / strategies.SONNET.plan).exists()


def test_the_limits_can_be_used_up(desk):
    guest.check({"A": 1.0, "ETF3": 0.6, "B": -0.2}, {"A", "B"})
