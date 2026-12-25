"""The evening booking with invented price files: gaps, halts, splits, missed days."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.data import calendar
from src.portfolio import settings, strategies
from src.portfolio.builder import Costs
from src.portfolio.nasdaq import Rules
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
    monkeypatch.setattr(daily, "rate", lambda day: 0.0)
    monkeypatch.setattr(daily, "LIVE", tmp_path)
    monkeypatch.setattr(calendar, "last_session", lambda now=None: DAYS[-1])
    free = Costs(fin_long=0, fin_short=0, etf_fee=0, lev_fee_2x=0, lev_fee_3x=0, index_bps=0, spread_mult=0)
    monkeypatch.setattr(settings, "load", lambda path: settings.Settings(Rules(), free, None, 1000.0))
    return files, strategies.BOT.account


def order(symbol, value, ref_day="2026-03-02"):
    return {"symbol": symbol, "action": "Kaufen", "value": value, "ref_day": ref_day, "ref_price": 100.0}


def test_missed_days_are_booked_one_after_the_other(world):
    files, db = world
    files["A"] = frame([100, 102, 104, 106, 108], [100, 103, 105, 107, 110])
    paper.place_orders("2026-03-03", [order("A", 200.0)], "vorher", db)
    assert daily.settle(strategies.BOT, lambda m: None) == 4
    log = paper.table("account", db)
    assert log["day"].tolist() == [str(d.date()) for d in DAYS[1:]]
    # two shares fixed at 100, bought at 102, worth 110 at the end
    assert log["equity"].iloc[-1] == pytest.approx(1000 + 2 * (110 - 102))
    assert daily.settle(strategies.BOT, lambda m: None) == 0                     # nothing is booked twice


def test_a_halted_share_keeps_its_value_and_catches_up_later(world):
    files, db = world
    files["H"] = frame([100, 100, np.nan, np.nan, 80], [100, 100, np.nan, np.nan, 90])
    paper.place_orders("2026-03-03", [order("H", -300.0)], "vorher", db)
    daily.settle(strategies.BOT, lambda m: None)
    log = paper.table("account", db)
    assert log["equity"].tolist() == pytest.approx([1000, 1000, 1000, 1030])       # 3 shares short, 100 -> 90
    assert paper.load_state(db).marks["H"] == "2026-03-06"


def test_a_split_between_two_bookings_changes_nothing(world, monkeypatch):
    files, db = world
    files["S"] = frame([100, 100, 100], [100, 100, 104], DAYS[:3])
    paper.place_orders("2026-03-03", [order("S", 400.0)], "vorher", db)
    monkeypatch.setattr(calendar, "last_session", lambda now=None: DAYS[2])
    daily.settle(strategies.BOT, lambda m: None)
    assert paper.load_state(db).equity == pytest.approx(1016)
    files["S"] = frame([10, 10, 10, 10.4, 10.4], [10, 10, 10.4, 10.4, 10.4])       # 10:1, whole history restated
    monkeypatch.setattr(calendar, "last_session", lambda now=None: DAYS[-1])
    daily.settle(strategies.BOT, lambda m: None)
    assert paper.load_state(db).equity == pytest.approx(1016)


def test_plan_made_a_day_earlier_keeps_its_number_of_shares(world):
    files, db = world
    files["A"] = frame([100, 110, 120, 120, 120], [100, 110, 120, 120, 120])
    paper.place_orders("2026-03-04", [order("A", 100.0, "2026-03-02")], "vorher", db)      # one share at 100
    daily.settle(strategies.BOT, lambda m: None)
    assert paper.load_state(db).positions["A"] == pytest.approx(120)


def test_a_vanished_company_is_paid_out(world, monkeypatch):
    files, db = world
    many = calendar.trading_days("2026-03-02", "2026-03-20")
    files["SPY"] = frame([500] * len(many), [500] * len(many), many)
    files["G"] = frame([50, 50], [50, 50], many[:2])
    monkeypatch.setattr(calendar, "last_session", lambda now=None: many[-1])
    paper.place_orders("2026-03-03", [order("G", 100.0)], "vorher", db)
    daily.settle(strategies.BOT, lambda m: None)
    s = paper.load_state(db)
    assert "G" not in s.positions and s.equity == pytest.approx(1000)
    assert paper.table("trades", db)["closed"].notna().all()


def test_an_order_waits_for_a_price_that_comes_late(world, monkeypatch):
    files, db = world
    files["L"], day = frame([100], [100], DAYS[:1]), DAYS[1]
    paper.place_orders("2026-03-03", [order("L", 200.0)], "vorher", db)
    monkeypatch.setattr(calendar, "last_session", lambda now=None: day)
    told = []
    monkeypatch.setattr(daily, "_still_coming", lambda d: True)                       # first evening run
    assert daily.settle(strategies.BOT, told.append) == 0 and "fehlen noch für L" in told[0]
    assert len(paper.open_orders(db)) == 1
    files["L"] = frame([100, 110], [100, 121], DAYS[:2])
    assert daily.settle(strategies.BOT, told.append) == 1
    assert paper.load_state(db).equity == pytest.approx(1022)


def test_the_second_evening_run_waits_no_longer(world, monkeypatch):
    files, db = world
    files["L"] = frame([100], [100], DAYS[:1])
    paper.place_orders("2026-03-03", [order("L", 200.0)], "vorher", db)
    monkeypatch.setattr(calendar, "last_session", lambda now=None: DAYS[1])
    assert daily.settle(strategies.BOT, lambda m: None) == 1                          # that day is long over
    assert paper.table("orders", db)["status"].tolist() == ["nicht ausgeführt"]
    at = pd.Timestamp.now(tz=calendar.NY)
    today = at.tz_localize(None).normalize()
    assert daily._still_coming(today) == (at.hour * 60 + at.minute < 17 * 60 + 45) and daily._still_coming(today + pd.Timedelta(days=1))


def test_a_held_share_without_a_last_price_is_not_sold(world):
    _, db = world
    paper.place_orders("2026-03-03", [order(s, 10.0) for s in ("A", "B", "C", "D")], "vorher", db)
    close, ok = np.full((12, 5), 10.0), np.ones((12, 5), bool)
    ok[11, :], close[10, 1:] = False, np.nan          # A: price is there, not chosen; B, C, D, E: last price missing
    ok[4:, 2] = False                                 # C has been gone for longer than a week
    x = SimpleNamespace(m=SimpleNamespace(ids=["A", "B", "C", "D", "E"], ac=close), ok=ok)
    daily._bridge_gaps(x, 11, lambda m: None)
    assert ok[11].tolist() == [False, True, False, True, False]                       # E belongs to nobody


def test_orders_in_the_market_are_never_replaced(world):
    files, db = world
    paper.place_orders("2026-03-03", [order("A", 200.0)], "vorläufig", db)
    paper.place_orders("2026-03-03", [order("A", 100.0)], "morgens", db)                # same auction: allowed
    assert paper.open_orders(db)["value"].tolist() == [100.0]
    before, after = pd.Timestamp("2026-03-03 09:20", tz=calendar.NY), pd.Timestamp("2026-03-03 11:00", tz=calendar.NY)
    assert daily.in_market(strategies.BOT, before) is None
    assert daily.in_market(strategies.BOT, after) == pd.Timestamp("2026-03-03")
    with pytest.raises(RuntimeError, match="nicht abgerechnet"):
        paper.place_orders("2026-03-04", [order("A", 50.0)], "mittags", db)
    assert paper.open_orders(db)["trade_day"].tolist() == ["2026-03-03"]


@pytest.mark.parametrize("now, want, text", [
    (0, 10, "Kaufen"), (0, -10, "Leerverkaufen"), (10, 0, "Verkaufen"), (-10, 0, "Zurückkaufen"),
    (10, 15, "Aufstocken"), (10, 5, "Verkleinern"), (-10, -15, "Leerverkauf aufstocken"),
    (-10, -5, "Leerverkauf verkleinern"), (10, -5, "Drehen auf Leerverkauf")])
def test_order_names(now, want, text):
    assert daily._action(now, want) == text


@pytest.fixture
def planned(world, monkeypatch, tmp_path):
    """The first two accounts with one share each, a ranking that is always ready and plans that are only noted down."""
    files, _ = world
    files["A"] = frame([100, 100, 100, 100, 110], [100, 100, 100, 100, 110])
    monkeypatch.setattr(daily, "LIVE", tmp_path)
    monkeypatch.setattr(daily.refresh, "update_all", lambda held, everything, log: [])
    decided = []
    monkeypatch.setattr(daily, "decide", lambda which, log, warnings: (decided.extend(s.name for s in which) or [(s, {}) for s in which], []))
    for s, value in zip(strategies.ALL, (100.0, 1000.0)):
        paper.place_orders("2026-03-03", [order("A", value)], "vorher", s.account)
    return decided


def test_a_guest_is_booked_but_never_planned(planned):
    paper.place_orders("2026-03-03", [order("A", 500.0)], "vorher", strategies.SONNET.account)
    assert daily.held() == ("A",)                                                      # ordered shares need prices, too
    daily.run(lambda m: None)
    assert planned == [s.name for s in strategies.ALL] and paper.load_state(strategies.SONNET.account).equity == pytest.approx(1050)
    assert daily.active() == list(strategies.ALL)                                      # no plan of its own yet
    (daily.LIVE / strategies.SONNET.plan).write_text("{\"trade_day\": \"2026-03-03\"}")
    assert daily.active() == [*strategies.ALL, strategies.SONNET]


def test_every_strategy_trades_its_own_account(planned):
    plans = daily.run(lambda m: None)
    assert [s.name for s, _ in plans] == planned == ["Bot", "Volles Risiko", "Bot mit Gold", "Langfristig", "Nasdaq-Bot"]
    assert [paper.load_state(s.account).equity for s in strategies.ALL] == pytest.approx([1010, 1100, 1000, 1000, 1000])      # 10 % on 100 €, on all, on nothing
    assert daily.held() == ("A",)


def test_trouble_in_one_account_does_not_stop_the_others(planned, monkeypatch):
    settle, told = daily.settle, []

    def broken(s, log):
        if s.name == "Bot":
            raise ValueError("kaputt")
        return settle(s, log)

    monkeypatch.setattr(daily, "settle", broken)
    with pytest.raises(ValueError, match="kaputt"):                                    # reported, but only at the end
        daily.run(told.append)
    assert planned == ["Volles Risiko", "Bot mit Gold", "Langfristig", "Nasdaq-Bot"] and any("Bot: ValueError: kaputt" in m for m in told)
    assert paper.load_state(strategies.RISK.account).day == "2026-03-06" and paper.load_state(strategies.BOT.account).day is None


def test_what_comes_before_the_decision(planned, monkeypatch):
    """The analyst reads with the new prices and before the first decision, but only if there is one to make."""
    heard, before = [], lambda: planned.append("liest") or ["Ollama antwortet nicht"]
    monkeypatch.setattr(daily, "decide", lambda which, log, warnings: (heard.extend(warnings) or planned.extend(s.name for s in which) or [], []))
    daily.run(lambda m: None, before=before)
    assert planned == ["liest", *(s.name for s in strategies.ALL)] and heard == ["Ollama antwortet nicht"]
    monkeypatch.setattr(calendar, "last_session", lambda now=None: DAYS[-1])
    monkeypatch.setattr(calendar, "next_open", lambda now=None: DAYS[-1] + pd.Timedelta(days=5))
    for s in strategies.ALL:
        paper.place_orders("2026-03-09", [order("A", 100.0, "2026-03-06")], "vorher", s.account)
    monkeypatch.setattr(calendar, "last_session", lambda now=None: DAYS[-1])
    planned.clear()
    daily.run(lambda m: None, before=before)
    assert planned == []                                                               # all orders are in the market


@pytest.fixture
def deciding(market, signal, monkeypatch, tmp_path):
    """The real decide() with an invented ranking; the orders of every strategy are only noted down with the score they come from."""
    from src.model.ranking import Ranking
    from src.runtime import record
    score, ok, ivol = signal
    t, m = 600, market
    x = SimpleNamespace(m=SimpleNamespace(days=m.days[:t + 1], ids=m.ids, shape=(t + 1, len(m.ids))), ok=ok[:t + 1], ivol=ivol[:t + 1], y=None, news=pd.DataFrame({"t": [t]}),
                        feats={"short_part": np.zeros((t + 1, len(m.ids)), np.float32), "short_ratio": np.zeros((t + 1, len(m.ids)), np.float32)})
    r = Ranking(score[:t + 1], np.zeros_like(score[:t + 1]), {}, pd.DataFrame({"date": [1]}))
    seen, told = {}, {}

    def snapshot(x, q, t, say=None):
        told[id(q)] = say
        return pd.DataFrame({"symbol": m.ids, "score": q.alpha(np.ones(q.slow.shape, np.float32), 40)[t], "slow": q.slow[t], "fast": q.fast[t]}), pd.DataFrame({"a": ["x"]})

    def orders(s, x, q, t, ranked, recent, trade_day, log):
        seen[s.name] = q.alpha(np.ones(q.slow.shape, np.float32), 40)[t]
        return {"orders": 0, "warnings": []}

    for name, value in {"_bridge_gaps": lambda *a: None, "_snapshot": snapshot, "_orders": orders, "_recent_news": lambda x, t: pd.DataFrame({"symbol": ["x"]}), "LIVE": tmp_path}.items():
        monkeypatch.setattr(daily, name, value)
    monkeypatch.setattr(daily.model_input, "build", lambda read: x)
    monkeypatch.setattr(daily.table, "make_table", lambda x: None)
    monkeypatch.setattr(daily.ranking, "rank_companies", lambda *a: r)
    monkeypatch.setattr(daily.ranking, "with_short_sellers", lambda r, feats, ok, w: type(r)(r.slow + w, r.fast, r.parts, r.weights))
    monkeypatch.setattr(record, "forecasts", lambda: pd.DataFrame({"symbol": ["F003"], "day": [m.days[t]], "points": [0.5]}))
    return seen, told, score[t]


def test_only_the_new_account_hears_the_analyst(deciding, monkeypatch, tmp_path):
    seen, told, score = deciding
    five = strategies.ALL
    plans, failed = daily.decide(five, lambda s: None)
    before = dict(seen)
    assert not failed and len(plans) == 5 and not (tmp_path / strategies.ANALYST.ranking).exists()
    monkeypatch.setattr(strategies, "ALL", (*five, strategies.ANALYST))
    plans, failed = daily.decide(strategies.ALL, lambda s: None)
    assert not failed and [s.name for s, _ in plans][-1] == "Bot mit Analyst"
    for name, v in before.items():
        np.testing.assert_array_equal(seen[name], v)
    gap = seen["Bot mit Analyst"] - seen["Bot"]
    assert gap[3] == pytest.approx(0.5 * np.sqrt(20)) and np.count_nonzero(gap) == 1
    history = pd.read_parquet(next((tmp_path / "history").glob("*.parquet")))
    assert {"score", "score_nasdaq", "score_bot_mit_analyst"} <= set(history) and "score_." not in history
    a, b = (pd.read_parquet(tmp_path / f).set_index("symbol")["score"] for f in ("ranking.parquet", strategies.ANALYST.ranking))
    assert (a != b).sum() == 1 and [t for t in told.values() if t is not None][0].index.tolist() == ["F003"]


def test_without_the_forecasts_only_the_new_account_stops(deciding, monkeypatch):
    from src.runtime import record
    monkeypatch.setattr(strategies, "ALL", (*strategies.ALL, strategies.ANALYST))
    monkeypatch.setattr(record, "forecasts", lambda: (_ for _ in ()).throw(OSError("fehlt")))
    said = []
    plans, failed = daily.decide(strategies.ALL, said.append)
    assert [s.name for s, _ in plans] == [s.name for s in strategies.ALWAYS] and len(failed) == 1 and any("Bot mit Analyst" in x for x in said)


def test_a_strategy_whose_orders_are_in_the_market_waits(planned, monkeypatch):
    monkeypatch.setattr(calendar, "last_session", lambda now=None: DAYS[0])             # nothing can be settled yet
    monkeypatch.setattr(calendar, "next_open", lambda now=None: DAYS[2])
    paper.place_orders("2026-03-03", [], "vorher", strategies.RISK.account)             # the second one has no orders
    assert [s.name for s, _ in daily.run(lambda m: None)] == ["Volles Risiko", "Bot mit Gold", "Langfristig", "Nasdaq-Bot"]
    assert len(paper.open_orders(strategies.BOT.account)) == 1
