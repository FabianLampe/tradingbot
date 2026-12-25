"""The live record of the analyst and its account."""
import json
import sys
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.data import calendar
from src.explain import press_figures, reasons
from src.model import press_exam, press_model as pm, ranking
from src.model.ranking import ANALYST, Ranking
from src.portfolio import backtest, settings, strategies
from src.runtime import daily, jobs, record

NY = calendar.NY


@pytest.fixture(autouse=True)
def own_files(monkeypatch, tmp_path):
    """Nothing here may touch the real record or the real exam."""
    for where, name in ((record, "FILE"), (record, "STATUS"), (press_exam, "RESULT"), (press_exam, "FORECASTS")):
        monkeypatch.setattr(where, name, tmp_path / getattr(where, name).name)
    monkeypatch.setattr(pm, "OUT", tmp_path)
    monkeypatch.setattr(strategies, "EXAM", tmp_path / "hidden.json")
    return tmp_path


def exam(verdict="bestanden", main=1, **more) -> None:
    press_exam.RESULT.write_text(json.dumps({"verdict": verdict, "main": main, **more}), encoding="utf-8")


def past(rows=(), n=400, seed=0) -> pd.DataFrame:
    """Forecasts of the exam: some of the learning years, and those in `rows` (symbol, day, forecast)."""
    rng = np.random.default_rng(seed)
    old = pd.DataFrame({"symbol": "OLD", "day": pd.Timestamp("2020-06-01"), "forecast_1": rng.normal(0, 0.2, n), "forecast_2": rng.normal(0, 0.5, n)})
    new = pd.DataFrame([{"symbol": s, "day": pd.Timestamp(d), "forecast_1": f, "forecast_2": f} for s, d, f in rows], columns=old.columns)
    d = pd.concat([old, new.astype(old.dtypes)], ignore_index=True).assign(accession_no=lambda x: [f"e{i}" for i in range(len(x))])
    d.to_parquet(press_exam.FORECASTS)
    return d


# ------------------------------------------------------------- the switch ----

def test_nothing_happens_before_the_exam_is_passed(monkeypatch):
    monkeypatch.setattr(jobs, "start", lambda *a: pytest.fail("must not start"))
    assert not record.on() and jobs.read_new() == []
    exam("nicht bestanden")
    assert not record.on() and jobs.read_new() == [] and not strategies.worth_an_account()


def test_the_account_needs_the_word_of_the_exam():
    assert not strategies.worth_an_account()                       # no result yet
    exam()
    assert record.on() and not strategies.worth_an_account()       # passed, the replay in the bot is still missing
    exam(worth_an_account=False)
    assert not strategies.worth_an_account()
    strategies.EXAM.write_text("{ broken", encoding="utf-8")
    assert not strategies.worth_an_account()                       # the other accounts must not suffer from this file
    exam(worth_an_account=True)
    before = strategies.ALL
    strategies.update()
    assert strategies.ALL == (*before, strategies.ANALYST)
    strategies.update()
    assert strategies.ALL == (*before, strategies.ANALYST)


def test_the_account_has_the_rules_of_the_bot():
    a, b = settings.load(strategies.ANALYST.config), settings.load(strategies.BOT.config)
    assert a.rules.analyst == 1.0 and replace(a.rules, analyst=0.0) == b.rules
    assert (a.costs, a.weekday, a.start_capital) == (b.costs, b.weekday, b.start_capital)
    assert all(settings.load(s.config).rules.analyst == 0 for s in strategies.accounts() if s != strategies.ANALYST)
    own = [(s.account, s.plan, s.share, s.results) for s in (*strategies.accounts(), strategies.ANALYST)]
    assert all(len({x[i] for x in own}) == len(own) for i in range(4))
    assert strategies.ANALYST.results != pm.OUT.name and strategies.ANALYST.name in backtest.VARIANTS


# ------------------------------------------------------------ what counts ----

def release(a, day, known="2027-01-12 21:05", symbol="A", **more) -> dict:
    return {"accession_no": a, "symbol": symbol, "day": pd.Timestamp(day), "known_at": pd.Timestamp(known, tz="UTC"), **more}


def test_only_what_was_written_before_the_opening_counts_and_it_never_changes():
    d = pd.DataFrame([release("a", "2027-01-13", forecast_1=0.1, forecast_2=0.3), release("b", "2027-01-12", forecast_1=-0.2, forecast_2=0.1),
                      release("c", "2027-01-13", forecast_1=np.nan, forecast_2=np.nan), release("x", "2027-01-13", forecast_1=0.5, forecast_2=0.5)])
    swing = np.full(4, 0.1)
    early, late = pd.Timestamp("2027-01-13 08:50", tz=NY), pd.Timestamp("2027-01-13 09:31", tz=NY)
    assert record.write(d, {"a", "b", "c"}, 1, swing, early) == 1                  # b had its opening yesterday, c has no forecast, x is not ours
    t = record.table("forecasts").set_index("accession_no")
    assert t["in_time"].to_dict() == {"a": 1, "b": 0} and t.at["a", "expected"] == pytest.approx(0.01)
    assert record.write(d.assign(forecast_1=9.0), {"a", "b"}, 1, swing, early) == 0
    pd.testing.assert_frame_equal(record.table("forecasts").set_index("accession_no"), t)
    assert record.write(pd.DataFrame([release("d", "2027-01-13", forecast_1=0.1, forecast_2=0.3)]), {"d"}, 1, swing[:1], late) == 0
    assert record.table("forecasts").set_index("accession_no").at["d", "in_time"] == 0


def test_version_two_is_brought_to_the_same_size():
    past()
    rng = np.random.default_rng(3)
    d = pd.DataFrame([release(f"n{i}", "2020-01-02", forecast_1=a, forecast_2=b) for i, (a, b) in enumerate(rng.normal(0, (0.1, 0.5), (300, 2)))]
                     + [release("a", "2027-01-13", forecast_1=0.1, forecast_2=0.5)])
    record.write(d, {"a"}, 2, np.ones(len(d)), pd.Timestamp("2027-01-13 08:50", tz=NY))
    assert record.table("forecasts")["expected"].iloc[0] == pytest.approx(0.1, rel=0.2)


# ------------------------------------------------------------ the verdict ----

def months(values, n=500) -> pd.DataFrame:
    return pd.DataFrame({"n": n, "ic": values}, index=pd.period_range("2027-01", periods=len(values), freq="M"))


def test_the_verdict_comes_after_twelve_and_after_twenty_four_months():
    good, rng = 0.06 + np.random.default_rng(1).normal(0, 0.05, 24), np.random.default_rng(2)
    assert record.verdict(months(good[:11]))["verdict"] == "läuft"
    first = record.verdict(months(good[:12]))
    assert first["verdict"] == "bestätigt" and first["after"] == 12
    assert record.verdict(months(np.r_[good[:12], np.full(12, -0.3)])) == first                     # what comes later does not change it
    bad = -0.02 + rng.normal(0, 0.01, 24)
    assert record.verdict(months(bad[:12])) | {"ic": 0, "t": 0} == {"verdict": "nicht bestätigt", "after": 12, "ic": 0, "t": 0}
    weak = np.tile([0.09, -0.07], 12) + 0.005                                                        # above zero, but unsure
    assert record.verdict(months(weak[:12]))["verdict"] == record.verdict(months(weak[:23]))["verdict"] == "noch offen"
    assert record.verdict(months(weak))["verdict"] == "nicht bestätigt" and record.verdict(months(weak))["after"] == 24


def test_a_month_is_over_once_its_last_twenty_days_are():
    days = calendar.trading_days("2027-01-04", "2027-06-30")
    january = pd.Period("2027-01")
    last = days.get_loc(pd.Timestamp("2027-01-29"))
    assert not record.over(january, days[:last + 20 + 1])          # the opening that settles it is the one still to come
    assert record.over(january, days[:last + 20 + 2])
    assert not record.over(pd.Period("2027-07"), days)


def test_the_judge_looks_only_at_what_was_in_time():
    days = calendar.trading_days("2027-01-04", "2027-04-30")
    rng, n = np.random.default_rng(5), 800
    t = np.sort(rng.integers(0, 60, n))
    y = rng.normal(0, 1, n)
    d = pd.DataFrame({"accession_no": [f"a{i}" for i in range(n)], "symbol": "A", "day": days[t], "t": t, "y_20": np.where(t <= len(days) - 22, y, np.nan), "ret_20": y / 10})
    late = np.arange(n) % 10 == 0
    f = np.where(late, -5 * y, 0.3 * y + rng.normal(0, 1, n))
    written = pd.DataFrame({"accession_no": d["accession_no"], "symbol": "A", "day": d["day"].dt.strftime("%Y-%m-%d"), "in_time": (~late).astype(int), "main": 1,
                            "forecast_1": f, "forecast_2": rng.normal(0, 1, n)})
    known = pd.concat([d[["accession_no", "day"]], pd.DataFrame({"accession_no": ["unread"], "day": [days[-1]]})])       # it may still be read
    r = record.judge(d, written, known, days)
    assert r["forecasts"] == 720 and r["too_late"] == 80 and r["verdict"] == "läuft"
    assert r["main"]["ic"] > 0.15 and r["main"]["best"] > 0 > r["main"]["worst"] and abs(r["other"]["ic"]) < 0.12
    assert [m["month"] for m in r["months"]] == ["2027-01", "2027-02", "2027-03"] and r["full_months"] == 3
    json.dumps(r)
    empty = record.judge(d, written.head(0), d[["accession_no", "day"]], days)                       # the first days
    assert empty["forecasts"] == 0 and empty["verdict"] == "läuft" and empty["main"]["ic"] is None
    json.dumps(empty)


# ------------------------------------------------------------ the reading ----

def reader(monkeypatch, answer={"results": True, "sales": 1}, text="Sales rose. " * 40, there=True):
    reg = pd.DataFrame({"cik": ["1", "2"], "name": ["Alpha Inc", "Beta Inc"]}, index=pd.Index(["A", "B"], name="symbol"))
    monkeypatch.setattr(record.us_universe, "registry", lambda: reg)
    monkeypatch.setattr(record.pd, "read_csv", lambda *a, **k: pd.DataFrame({"symbol": ["A", "B"], "cik": ["1", "2"]}))
    monkeypatch.setattr(record.analyst, "available", lambda: there)
    monkeypatch.setattr(record.analyst, "unload", lambda: None)
    monkeypatch.setattr(record.press_reader, "read", lambda t: answer)
    asked = []
    monkeypatch.setattr(record.press_releases, "fetch", lambda cik, a, pace: asked.append((cik, a)) or ("EX-99.1", text))
    return asked


def fresh(*rows) -> pd.DataFrame:
    return pd.DataFrame([release(a, "2027-01-13", symbol=s, known=k) for a, s, k in rows])


SOON = lambda minutes=30: pd.Timestamp.now(tz=NY) + pd.Timedelta(minutes=minutes)


def test_every_answer_is_stored_once(monkeypatch):
    asked = reader(monkeypatch)
    new = fresh(("a", "A", "2027-01-12 21:05"), ("b", "B", "2027-01-12 21:10"))
    assert record.read(new, SOON(), lambda s: None) == "" and asked == [("1", "a"), ("2", "b")]
    d = record.table("releases")
    assert d["accession_no"].tolist() == ["a", "b"] and d["ok"].tolist() == [1, 1] and json.loads(d["answers"][0])["sales"] == 1
    monkeypatch.setattr(record.pm, "answers", lambda years: pd.DataFrame({"accession_no": ["old"], "known_at": [pd.Timestamp("2026-01-05", tz="UTC")], "cik": ["9"],
                                                                         "version": [record.press_reader.VERSION], "ok": [True], "results": [True], "sales": [2]}))
    answers, figures = record.said()
    assert answers["accession_no"].tolist() == ["old", "a", "b"] and answers["sales"].tolist() == [2, 1, 1] and list(figures.columns) == press_figures.COLUMNS


def test_a_text_that_is_not_there_yet_is_tried_again(monkeypatch):
    reader(monkeypatch, text="")
    now = pd.Timestamp.now(tz="UTC")
    new = fresh(("new", "A", "2027-01-12 21:05"), ("old", "B", "2027-01-12 21:10")).assign(known_at=[now, now - pd.Timedelta(days=3)])
    record.read(new, SOON(), lambda s: None)
    d = record.table("releases")
    assert d["accession_no"].tolist() == ["old"] and json.loads(d["answers"][0]) == {"results": False}


def test_a_company_with_two_numbers(monkeypatch):
    reader(monkeypatch)
    monkeypatch.setattr(record.pd, "read_csv", lambda *a, **k: pd.DataFrame({"symbol": ["A", "A", "B"], "cik": ["1", "7", "2"]}))
    asked, texts = [], {"1": ("", ""), "7": ("EX-99.1", "Sales rose. " * 40), "2": None}
    monkeypatch.setattr(record.press_releases, "fetch", lambda cik, a, pace: asked.append(cik) or texts[cik])
    record.read(fresh(("a", "A", "2027-01-12 21:05"), ("b", "B", "2027-01-12 21:10")), SOON(), lambda s: None)
    assert sorted(asked) == ["1", "2", "7"] and record.table("releases")["accession_no"].tolist() == ["a"]       # b is tried again later


def test_the_opening_does_not_wait(monkeypatch):
    asked = reader(monkeypatch)
    new = fresh(("a", "A", "2027-01-12 21:05"))
    assert "Die Zeit reichte nur für 0 von 1" in record.read(new, SOON(-1), lambda s: None) and not asked
    monkeypatch.setattr(record.press_releases, "fetch", lambda cik, a, pace: pace.rest(630))
    assert "SEC" in record.read(new, SOON(), lambda s: None) and record.table("releases").empty
    reader(monkeypatch, there=False)
    assert "Ollama" in record.read(new, SOON(), lambda s: None)
    assert record.read(new.head(0), SOON(), lambda s: None) == ""


def test_the_run_starts_the_reading_only_if_there_is_time(monkeypatch):
    exam()
    started = []
    monkeypatch.setattr(jobs.analyst, "unload", lambda: None)
    monkeypatch.setattr(jobs, "start", lambda script, name, minutes: started.append(minutes) or True)
    opens = lambda minutes: monkeypatch.setattr(jobs.calendar, "next_open", lambda: None) or monkeypatch.setattr(record, "opening", lambda day: SOON(minutes))
    opens(600)
    record.STATUS.write_text(json.dumps({"problem": ""}), encoding="utf-8")
    assert jobs.read_new() == [] and started == [40]
    opens(20.5)
    assert jobs.read_new() == [] and started == [40, 8]
    opens(14)
    assert "keine Zeit" in jobs.read_new()[0] and len(started) == 2
    opens(600)
    record.STATUS.write_text(json.dumps({"problem": "Ollama"}), encoding="utf-8")
    assert jobs.read_new() == ["Eigener Analyst: Ollama"]
    monkeypatch.setattr(jobs, "start", lambda *a: False)
    assert "fehlgeschlagen" in jobs.read_new()[0]
    monkeypatch.setattr(jobs, "start", lambda *a: 1 / 0)                         # whatever happens, the others get their orders
    assert "ZeroDivisionError" in jobs.read_new()[0]


# ------------------------------------------------------- like in the exam ----

def test_the_live_forecasts_are_those_of_the_exam(monkeypatch):
    """The same releases through both ways: press_exam.evaluate() and record.forecast()."""
    rng, n, days = np.random.default_rng(8), 9000, pd.bdate_range("2012-01-02", "2026-06-30")
    t = np.sort(rng.integers(0, len(days), n))
    y, x = rng.normal(size=n), rng.normal(size=(n, len(pm.FEATURES)))
    d = pd.DataFrame({"accession_no": [f"{i:05d}" for i in range(n)], "symbol": rng.choice(list("ABCDEFGH"), n), "day": days[t], "t": t,
                      "known_at": days[t].tz_localize("UTC"), "y_20": np.where(t < len(days) - 21, y, np.nan), "ret_20": y / 100, "quoted": 20.0, "late": y, "late_ret": y / 100})
    tables = pd.DataFrame(rng.normal(100, 20, (n, len(press_figures.COLUMNS) - 1)), columns=press_figures.COLUMNS[1:]).assign(cash_months=3.0, accession_no=d["accession_no"])
    monkeypatch.setattr(pm, "happened", lambda p, known: known.drop(columns=["quoted", "late", "late_ret"]))
    monkeypatch.setattr(pm, "happened_late", lambda p, known: known[["accession_no", "quoted", "late", "late_ret"]])
    monkeypatch.setattr(pm, "features", lambda a: pd.DataFrame(x[a["row"].to_numpy()], columns=pm.FEATURES))
    monkeypatch.setattr(press_figures, "of", lambda wanted, years: tables[tables["accession_no"].isin(wanted)])
    _, versions = press_exam.evaluate(d, x, tables, 1)
    d = d.assign(row=np.arange(len(d)))
    said = d[["accession_no", "row"]]
    live = tables.tail(500)                                         # as if the last ones had been read by the daily run
    got = record.forecast(None, d.drop(columns="row").sample(frac=1, random_state=1), said, live)
    assert np.isfinite(versions[2][-50:]).all() and got["accession_no"].tolist() == d["accession_no"].tolist()
    np.testing.assert_allclose(got["forecast_1"], versions[1])
    np.testing.assert_allclose(got["forecast_2"], versions[2])


def test_the_scores_are_those_of_the_exam(market):
    m = market
    days = m.days
    f = [("F001", days[500], 0.3), ("F002", days[505], -0.2), ("F001", days[510], 0.1), ("GONE", days[500], 0.4), ("F003", days[-1], 0.5)]
    exam()
    past(f)
    got = record.grid(record.forecasts(), m)
    d = pd.DataFrame([(days.get_loc(t), m.ids.index(s), v) for s, t, v in f if s != "GONE"], columns=["t", "j", "v"])
    np.testing.assert_array_equal(got, press_exam.add_to(np.zeros(m.shape, np.float32), d["t"].to_numpy(), d["j"].to_numpy(), d["v"].to_numpy()))
    r = Ranking(np.zeros(m.shape, np.float32), np.zeros(m.shape, np.float32), {}, pd.DataFrame())
    base = backtest.score_of(r)
    np.testing.assert_array_equal(backtest.score_of(ranking.with_analyst(r, got)), base + got)
    x = SimpleNamespace(m=m, ivol=np.full(m.shape, 0.02, np.float32))
    seen = record.latest(record.forecasts(), x, 512)
    assert seen["analyst_age"].to_dict() == {"F001": 2.0, "F002": 7.0} and seen.at["F001", "analyst"] == pytest.approx(0.1 * 0.02 * np.sqrt(20))
    assert record.latest(record.forecasts(), x, 499).empty


def test_a_recorded_forecast_reaches_the_account(market):
    m, day = market, market.days[600]
    exam()
    past()
    d = pd.DataFrame([release("a", day, symbol="F007", forecast_1=0.25, forecast_2=0.5)])
    record.write(d, {"a"}, 1, np.ones(1), record.opening(day) - pd.Timedelta(minutes=30))
    got = record.grid(record.forecasts(), m)
    j = m.ids.index("F007")
    assert got[600, j] == pytest.approx(0.25 * np.sqrt(20)) and got[601, j] == pytest.approx(0.25 * np.sqrt(20) * 0.4 * 0.95) and got[620, j] == 0
    assert np.count_nonzero(got) == 20


# ---------------------------------------------------------- on the screen ----

def test_the_reasons_name_the_analyst():
    r = Ranking(np.zeros((1, 3), np.float32), np.zeros((1, 3), np.float32), {"Trend": np.array([[0.5, 0.5, 0.5]])}, pd.DataFrame())
    r = ranking.with_analyst(r, np.array([[0.4, 0.0, -0.4]], np.float32))
    p = reasons.contributions(r, 0)
    assert p[ANALYST][0] > 0 == p[ANALYST][1] > p[ANALYST][2] and p[ANALYST][0] == pytest.approx(0.4 / r.extra[0].std())
    v = pd.Series({"analyst": 0.012, "analyst_age": 3.0, "year": 0.2, "off_high": -0.1})
    assert reasons.phrase(ANALYST, True, v, []) == "Analyst: Pressemitteilung gut (vor 3 Börsentagen, +1,2 % in einem Monat erwartet)"
    assert "von heute" in reasons.phrase(ANALYST, True, v.replace(3.0, 0.0), []) and "vor 1 Börsentag," in reasons.phrase(ANALYST, True, v.replace(3.0, 1.0), [])
    assert reasons.phrase(ANALYST, False, v, []) == reasons.phrase(ANALYST, False, pd.Series({"year": 0.1}), []) == "Analyst: Pressemitteilung schlecht"
    assert ANALYST in reasons.WHAT
