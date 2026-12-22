import dataclasses

import numpy as np
import pandas as pd
import pytest

from src.data import calendar, price_archive, prices
from src.features import panel


def ny(stamp: str) -> pd.Timestamp:
    return pd.Timestamp(stamp, tz="America/New_York")


def test_running_day_is_not_a_finished_day():
    assert calendar.last_session(ny("2026-12-22 08:30")) == pd.Timestamp("2026-12-21")
    assert calendar.last_session(ny("2026-12-22 15:59")) == pd.Timestamp("2026-12-21")
    assert calendar.last_session(ny("2026-12-22 16:30")) == pd.Timestamp("2026-12-22")
    assert calendar.last_session(ny("2026-12-27 12:00")) == pd.Timestamp("2026-12-24")      # Sunday after Christmas


def test_orders_go_to_an_opening_that_can_still_be_reached():
    assert calendar.next_open(ny("2026-12-22 08:30")) == pd.Timestamp("2026-12-22")
    assert calendar.next_open(ny("2026-12-22 09:28")) == pd.Timestamp("2026-12-23")
    assert calendar.next_open(ny("2026-12-24 20:00")) == pd.Timestamp("2026-12-28")


def _frame(days, close, adj=None):
    c = np.asarray(close, float)
    a = c if adj is None else np.asarray(adj, float)
    return pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "adj_close": a, "volume": 1000.0},
                        index=pd.DatetimeIndex(days, name="date"))


def test_a_split_leaves_no_jump_in_the_history():
    d = pd.bdate_range("2024-01-01", periods=6)
    old = _frame(d[:5], [100, 101, 102, 103, 104])
    new = _frame(d[3:], [10.3, 10.4, 10.5])                       # 10:1 split, history restated
    both = prices.merge_history(old, new)
    assert both["close"].round(3).tolist() == [10.0, 10.1, 10.2, 10.3, 10.4, 10.5]
    assert both["volume"].iloc[0] == pytest.approx(10_000) and len(both) == 6


def test_a_dividend_changes_only_the_adjusted_price():
    d = pd.bdate_range("2024-01-01", periods=5)
    old = _frame(d[:4], [100, 100, 100, 100])
    new = _frame(d[2:], [100, 100, 98], adj=[98, 98, 98])
    both = prices.merge_history(old, new)
    assert both["close"].tolist() == [100, 100, 100, 100, 98]
    assert both["adj_close"].tolist() == [98] * 5


def test_histories_without_overlap_are_reloaded():
    a = _frame(pd.bdate_range("2024-01-01", periods=3), [1, 2, 3])
    b = _frame(pd.bdate_range("2024-03-01", periods=3), [1, 2, 3])
    assert prices.merge_history(a, b) is None


def test_a_reload_never_loses_history():
    """Yahoo suddenly knew only one day of MarketAxess: 15 years of prices were gone."""
    d = pd.bdate_range("2024-01-01", periods=60)
    old = _frame(d[:50], np.linspace(100, 110, 50))
    kept = prices.never_shorter(old, _frame(d[50:51], [111]))
    assert len(kept) == 51 and kept["close"].iloc[-1] == 111 and kept["close"].iloc[0] == 100
    assert prices.never_shorter(old, _frame(d[50:51], [11])) is old                    # a jump: not the same basis
    assert len(prices.never_shorter(old, _frame(d, np.linspace(50, 56, 60)))) == 60     # a complete reload replaces all
    assert len(prices.never_shorter(old, _frame(d[45:], np.linspace(54, 56, 15)))) == 60


def test_archive_pieces_are_brought_onto_one_basis():
    """FNSPID files consist of downloads from different years, joined on 2020-07-06."""
    days = pd.DatetimeIndex(["2020-06-30", "2020-07-01", "2020-07-02", "2020-07-06", "2020-07-07", "2020-07-08"])
    # a later 1:8 split is only known to the second piece, a dividend of 2 % is paid on 07-08
    close = pd.Series([10.0, 10.5, 10.0, 80.0, 84.0, 82.0], index=days)
    adj = pd.Series([10.0, 10.5, 10.0, 80.0 * 0.9 * 0.98, 84.0 * 0.9 * 0.98, 82.0 * 0.9], index=days)
    d = pd.DataFrame({"open": close, "high": close, "low": close, "close": close, "adj_close": adj, "volume": 8e6})
    out = price_archive.one_basis(d)
    assert out["close"].tolist() == pytest.approx([80, 84, 80, 80, 84, 82])
    assert out["adj_close"].pct_change().iloc[1:].tolist() == pytest.approx([0.05, -1 / 21, 0, 0.05, 82 / (84 * 0.98) - 1])
    assert (out["close"] * out["volume"]).tolist() == pytest.approx((d["close"] * d["volume"]).tolist())
    clean = d.iloc[3:]
    pd.testing.assert_frame_equal(price_archive.one_basis(clean), clean, check_exact=False)      # nothing to repair


def test_a_share_listed_twice_counts_once(market, monkeypatch):
    """After Fluidigm became TRLN, Yahoo went on listing LAB with the same prices and the same turnover."""
    reports = pd.DataFrame([(s, pd.Timestamp(d, tz="UTC"), "2.02") for s in market.ids for d in market.days[::60]],
                           columns=["symbol", "known_at", "item"])
    monkeypatch.setattr(panel.sec_events, "load", lambda: reports)
    monkeypatch.setattr(panel, "_quoted_price", lambda m: panel.lag(m.px))
    m = dataclasses.replace(market, adv=market.adv.copy())
    m.adv[:, 8] = m.adv[:, 7]
    m.adv[:, 9] = 2 * m.adv[:, 10]
    company = np.array([str({8: 7, 10: 9}.get(i, i)) for i in range(len(m.ids))])
    u = panel.select_universe(m, company)
    assert u[300:, [7, 8]].sum(1).max() == 1 and u[300:, 7].any()
    assert u[300:, 9].any() and not u[:, 10].any()          # otherwise the most traded share class


def test_a_share_with_a_broken_history_is_not_traded_for_a_year(market, monkeypatch):
    """1:50 split missing in the source: the "gain" must not make it a momentum winner."""
    m = dataclasses.replace(market, px=market.px.copy(), adv=market.adv.copy())
    m.px[300:, 5] *= 50
    reports = pd.DataFrame([(s, pd.Timestamp(d, tz="UTC"), "2.02") for s in m.ids for d in m.days[::60]],
                           columns=["symbol", "known_at", "item"])
    monkeypatch.setattr(panel.sec_events, "load", lambda: reports)
    monkeypatch.setattr(panel, "_quoted_price", lambda m: panel.lag(m.px))
    u = panel.select_universe(m, np.array([str(i) for i in range(len(m.ids))]))
    assert u[300, 5]                                       # nobody could know it that morning
    assert not u[301:301 + 252, 5].any()
    assert u[600:, 5].any() and u[301:553, 6].any()

