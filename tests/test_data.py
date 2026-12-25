import dataclasses
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from src.data import calendar, fundamentals, price_archive, prices, refresh
from src.features import fundamental_features, panel
from src.storage import db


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


def test_a_day_yahoo_forgets_stays_stored():
    """On 2026-12-23 Yahoo had lost all prices of the day before, and the stored ones were overwritten."""
    d = pd.bdate_range("2024-01-01", periods=6)
    old = _frame(d[:5], [100, 101, 102, 103, 104])
    last_gone = prices.merge_history(old, _frame(d[2:4], [102, 103]), fill=True)
    assert last_gone["close"].tolist() == [100, 101, 102, 103, 104]
    middle_gone = prices.merge_history(old, _frame(d[[2, 3, 5]], [10.2, 10.3, 10.5]), fill=True)      # and a 10:1 split
    assert middle_gone.index.equals(d) and middle_gone["close"].round(3).tolist() == [10.0, 10.1, 10.2, 10.3, 10.4, 10.5]


def test_a_hole_in_the_last_days_is_noticed():
    d = calendar.trading_days(pd.Timestamp("2026-12-01"), pd.Timestamp("2026-12-23"))
    hole, new = d[d != "2026-12-22"], d[-1:]
    want = pd.Timestamp("2026-12-23")
    assert refresh.missing_days({"SPY": d, "A": d, "NEW": new}, want) == []
    assert refresh.missing_days({"SPY": hole, "A": hole}, want) == [pd.Timestamp("2026-12-22")]
    assert refresh.missing_days({"SPY": d, "A": hole, "B": hole}, want) == [pd.Timestamp("2026-12-22")]
    assert refresh.missing_days({"SPY": d, **{str(i): d for i in range(20)}, "A": hole}, want) == []      # a single share may lack one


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



# ------------------------------------------------------------ files on disk ----

@pytest.fixture
def splits(monkeypatch, tmp_path):
    for name in ("SPLITS", "RAW_SPLITS", "LIVE_SPLITS"):
        monkeypatch.setattr(prices, name, tmp_path / getattr(prices, name).name)
    monkeypatch.setattr(db, "PRICES_DIR", tmp_path)
    pd.DataFrame([["OLD", "2020-08-31", "4:1"], ["OLD", "2026-12-21", "1:50"]], columns=["symbol", "report_date", "split_factor"]).to_parquet(prices.RAW_SPLITS)
    return tmp_path


def test_the_splits_do_not_need_the_raw_archive(splits):
    prices.import_splits()
    prices.RAW_SPLITS.unlink()                                                   # data/ was copied without data/raw
    assert fundamental_features.split_events()["factor"].tolist() == [4.0, 0.02]
    prices.SPLITS.unlink()
    with pytest.raises(FileNotFoundError, match="splits.parquet"):                # never silently without them
        fundamental_features.split_events()


def test_splits_of_companies_new_to_the_bot_are_kept(splits, monkeypatch):
    """Their whole history is loaded, so the splits come from there. What the archive has already is not counted twice."""
    f, day = _frame(["2026-12-21", "2026-12-22"], [10, 10]), pd.Timestamp

    def download(symbols, start=None, splits=None, **kw):
        if start is None:
            splits += [("NEW", day("2019-05-01"), 2.0), ("OLD", day("2020-08-31"), 4.0), ("OLD", day("2026-12-22"), 3.0)]
        return {s: f for s in symbols}

    monkeypatch.setattr(prices, "download_batch", download)
    assert prices.download_and_cache(["NEW", "OLD"], start="2026-12-01") == ["NEW", "OLD"]
    d = fundamental_features.split_events()
    assert d[d["symbol"] == "NEW"]["factor"].tolist() == [2.0]
    assert d[d["symbol"] == "OLD"]["factor"].tolist() == [4.0, 0.02]              # 21 and 22 December are one and the same event


def test_a_file_is_replaced_as_a_whole_or_not_at_all(tmp_path, monkeypatch):
    path, old = tmp_path / "t.parquet", pd.DataFrame({"a": [1]})
    db.save(old, path)
    monkeypatch.setattr(db.time, "sleep", lambda s: None)
    replace, tries = db.os.replace, []

    def busy(a, b):                                                              # Windows: the dashboard is reading the file
        tries.append(1)
        if len(tries) < 3:
            raise PermissionError
        replace(a, b)

    monkeypatch.setattr(db.os, "replace", busy)
    db.save(old * 2, path)
    assert pd.read_parquet(path)["a"].tolist() == [2] and len(tries) == 3
    monkeypatch.setattr(pd.DataFrame, "to_parquet", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError):
        db.save(old * 3, path)
    monkeypatch.undo()
    assert pd.read_parquet(path)["a"].tolist() == [2]


def test_a_rebuild_keeps_accounts_filed_after_the_archive(monkeypatch, tmp_path):
    fact = {"end": "2026-09-30", "filed": "2026-11-01", "val": 5.0, "form": "10-Q", "fy": 2026, "fp": "Q3", "accn": "x"}
    with zipfile.ZipFile(tmp_path / "facts.zip", "w") as z:
        z.writestr("CIK0000000001.json", json.dumps({"facts": {"us-gaap": {"Assets": {"units": {"USD": [fact]}}}}}))
    monkeypatch.setattr(fundamentals, "TABLE", tmp_path / "f.parquet")
    rows = [["A", "assets", "2026-09-30", "2026-12-20", 6.0], ["A", "assets", "2026-12-15", "2026-12-20", 7.0], ["B", "assets", "2026-12-15", "2026-12-20", 8.0],
            ["GONE", "assets", "2026-12-15", "2026-12-20", 9.0]]
    old = pd.DataFrame(rows, columns=["symbol", "item", "end", "filed", "value"])
    db.save(old.assign(end=pd.to_datetime(old["end"]), filed=pd.to_datetime(old["filed"])), fundamentals.TABLE)
    ciks = pd.DataFrame([["A", "0000000001"], ["B", "0000000002"]], columns=["symbol", "cik"]).assign(valid_from="", valid_to="", joint="")
    d = fundamentals.build(ciks, workers=1, path=tmp_path / "facts.zip")
    own = d[d["item"] == "assets"].sort_values(["symbol", "end"])
    assert own[["symbol", "value"]].values.tolist() == [["A", 5.0], ["A", 7.0], ["B", 8.0]]       # the first published figure counts
