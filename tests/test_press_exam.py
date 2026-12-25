"""The one test on the hidden years: nothing too early, nothing twice, nothing from the future."""
import json

import numpy as np
import pandas as pd
import pytest

from src.model import press_exam as ex
from src.model import press_model as pm
from src.runtime import reading, training

RNG = np.random.default_rng(11)


def releases(n: int = 9000, until: str = "2026-12-01") -> pd.DataFrame:
    """Invented releases from 2012 on, with pure luck as outcome."""
    days = pd.bdate_range("2012-01-02", until)
    t = np.sort(RNG.integers(0, len(days), n))
    y, late = RNG.normal(size=n), RNG.normal(size=n)
    return pd.DataFrame({"accession_no": np.arange(n).astype(str), "symbol": RNG.choice(list("ABCDEFGH"), n), "day": days[t], "t": t,
                         f"y_{pm.HORIZON}": y, f"ret_{pm.HORIZON}": y / 100, "late": late, "late_ret": late / 100})


def good(y: np.ndarray, how: float) -> np.ndarray:
    """A forecast that knows a little about the outcome."""
    return how * y + RNG.normal(size=len(y))


@pytest.fixture
def folder(tmp_path, monkeypatch):
    for name in ("GATE", "RESULT", "FORECASTS", "TRADED", "SEEN"):
        monkeypatch.setattr(ex, name, tmp_path / getattr(ex, name).name)
    return tmp_path


def no_prices(*_):
    raise AssertionError("prices were loaded")


# --------------------------------------------------------------- the gate ----

def test_the_gate_opens_only_for_a_real_effect():
    d = releases()
    fresh = RNG.random(len(d)) < 0.5
    y, late = d[f"y_{pm.HORIZON}"].to_numpy(), d["late"].to_numpy()
    luck = ex.judge_fresh(d, RNG.normal(size=len(d)), RNG.normal(size=len(d)), fresh)
    assert not luck["held"] and luck["main"] == 1
    f = good(y + late, 0.1)
    real = ex.judge_fresh(d, f, f + 0.01 * RNG.normal(size=len(d)), fresh)
    assert real["held"] and real["main"] == 1 and real["releases"] == fresh.sum()       # as good as version 1 is not enough
    better = ex.judge_fresh(d, f, good(y + late, 0.5), fresh)
    assert better["held"] and better["main"] == 2


def test_version_2_must_also_lead_at_the_close():
    d = releases()
    y, late = d[f"y_{pm.HORIZON}"].to_numpy(), d["late"].to_numpy()
    got = ex.judge_fresh(d, good(late, 0.3), good(y, 0.5), np.ones(len(d), bool))
    assert got["ahead"]["opening"]["t"] > 2 and got["ahead"]["close"]["ic"] < 0 and got["main"] == 1


def test_only_fresh_releases_count_for_the_gate():
    d = releases()
    y, fresh = d[f"y_{pm.HORIZON}"].to_numpy(), RNG.random(len(d)) < 0.5
    f = np.where(fresh, RNG.normal(size=len(d)), y)                        # perfect on what was known, luck on the rest
    assert not ex.judge_fresh(d, f, f, fresh)["held"]


def test_the_gate_is_stored_and_read_again(folder, monkeypatch):
    """From the answers to the file, with everything the training calls."""
    d = releases(8000, "2021-11-30")
    y = d[f"y_{pm.HORIZON}"].to_numpy()
    monkeypatch.setattr(pm, "outcomes", lambda: d.drop(columns=["late", "late_ret"]))
    monkeypatch.setattr(pm, "extras", lambda: d[["accession_no", "late", "late_ret"]].assign(quoted=10.0))
    monkeypatch.setattr(pm, "told", lambda o: o)
    monkeypatch.setattr(pm, "features", lambda d: pd.DataFrame({"a": good(y, 0.3)}))
    monkeypatch.setattr(pm, "FEATURES", ["a"])
    monkeypatch.setattr(pm, "second", lambda d, first, tables: first)
    monkeypatch.setattr(ex.press_figures, "of", lambda wanted, years: None)
    pd.DataFrame({"accession_no": d["accession_no"][:4000]}).to_parquet(ex.SEEN)
    said = []
    g = ex.gate(said.append)
    assert g["held"] and g["main"] == 1 and g["releases"] == 4000 and "gehalten" in said[0]
    assert ex.load(ex.GATE) == json.loads(json.dumps(g)) and ex.gate()["made"] == g["made"]


def test_the_gate_is_calculated_once(folder, monkeypatch):
    ex.GATE.write_text(json.dumps({"held": False, "main": 1}), encoding="utf-8")
    monkeypatch.setattr(pm, "outcomes", no_prices)
    assert ex.gate()["held"] is False


# --------------------------------------------------------------- the exam ----

def test_the_exam_waits_for_the_gate_and_for_all_texts(folder, monkeypatch):
    monkeypatch.setattr(pm, "prices", no_prices)
    with pytest.raises(RuntimeError, match="Gegenprobe"):
        ex.run(0)
    ex.GATE.write_text(json.dumps({"held": False, "main": 1}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="Gegenprobe"):
        ex.run(0)
    ex.GATE.write_text(json.dumps({"held": True, "main": 1}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="3 Texte"):
        ex.run(3)


def test_the_exam_is_taken_once(folder, monkeypatch):
    monkeypatch.setattr(pm, "prices", no_prices)
    ex.RESULT.write_text(json.dumps({"made": "2026-12-26 07:00", "verdict": "nicht bestanden"}), encoding="utf-8")
    assert ex.run(0)["verdict"] == "nicht bestanden"


def test_only_the_hidden_years_count(monkeypatch):
    d = releases(66_000, "2026-11-30")
    y, hidden = d[f"y_{pm.HORIZON}"].to_numpy(), (d["day"] >= ex.FIRST).to_numpy()
    before = np.where(hidden, RNG.normal(size=len(d)), y)                  # perfect up to 2021, then luck
    after = np.where(hidden, good(y, 0.2), RNG.normal(size=len(d)))
    for f, expected in ((before, "nicht bestanden"), (after, "bestanden")):
        monkeypatch.setattr(pm, "learn", lambda x, t, y, h, names, f=f: pm.Learned(f, pd.DataFrame()))
        monkeypatch.setattr(pm, "second", lambda d, first, tables: first)
        r, _ = ex.evaluate(d, RNG.normal(size=(len(d), 2)), None, 1)
        assert r["verdict"] == expected and r["rows"][0]["all"]["forecasts"] == hidden.sum()


def test_too_few_forecasts_are_no_verdict():
    assert ex.verdict({"forecasts": 100, "ic": 0.5, "t": 9.0}) == "zu wenige Prognosen"


def test_what_the_language_model_cannot_know_starts_in_february_2025():
    day = pd.Series(pd.to_datetime(["2021-12-31", "2022-01-03", "2025-01-31", "2025-02-03", "2026-12-01"]))
    got = ex.spans(day)
    assert got["all"].tolist() == [False, True, True, True, True]
    assert got["known"].tolist() == [False, True, True, False, False] and got["clean"].tolist() == [False, False, False, True, True]


def test_forecasts_do_not_use_what_happened_later():
    """The whole walk of both versions: other outcomes after a day must not change a forecast before it."""
    d, x = releases(6000, "2016-12-30"), RNG.normal(size=(6000, 3))
    names = [f"a{i}" for i in range(3)]
    t, cut = d["t"].to_numpy(), int(d["t"].median())
    y = d[f"y_{pm.HORIZON}"].to_numpy()
    other = np.where(t + pm.HORIZON >= cut, -5 * y, y)                      # was not known before the opening of day `cut`
    a, b = (pm.learn(x, t, v, pm.HORIZON, names).forecast for v in (y, other))
    k = t <= cut
    np.testing.assert_array_equal(a[k], b[k])
    assert not np.allclose(a[~k], b[~k])


def test_the_reading_list_never_touches_a_return(folder, monkeypatch):
    monkeypatch.setattr(pm.panel, "load_market", lambda until: "market")
    monkeypatch.setattr(pm.panel, "tradable", lambda m: "ok")
    monkeypatch.setattr(pm.panel, "forward_returns", no_prices)
    monkeypatch.setattr(pm, "decided", lambda m, ok: pd.DataFrame({"accession_no": ["old", "new"], "symbol": "A", "day": pd.to_datetime(["2021-12-30", "2022-01-03"])}))
    assert ex.worth_reading() == {"new"}
    monkeypatch.setattr(pm.panel, "load_market", no_prices)
    assert ex.worth_reading() == {"new"}                                   # made once


# ------------------------------------------------------------- in the bot ----

def test_a_forecast_fades_and_never_works_backwards():
    score = np.zeros((40, 2), np.float32)
    got = ex.add_to(score, np.array([5, 30]), np.array([0, 1]), np.array([1.0, np.nan]))
    a = got[:, 0] / np.sqrt(pm.HORIZON)
    assert (a[:5] == 0).all() and a[5] == pytest.approx(1) and a[6] == pytest.approx(0.4 * 0.95) and (np.diff(a[5:26]) <= 0).all()
    assert (a[25:] == 0).all() and (got[:, 1] == 0).all() and (score == 0).all()


def test_wrong_companies_stay_in_their_month():
    d = releases(3000)
    f = np.where(RNG.random(len(d)) < 0.9, RNG.normal(size=len(d)), np.nan)
    got, m = ex.wrong_company(d["day"], f, 1), pd.DatetimeIndex(d["day"]).to_period("M")
    assert (np.isfinite(got) == np.isfinite(f)).all() and np.nanmean(got == f) < 0.2
    pd.testing.assert_series_equal(pd.Series(got).groupby(m).sum(), pd.Series(f).groupby(m).sum())
    assert not np.array_equal(got, ex.wrong_company(d["day"], f, 2), equal_nan=True)


def test_version_2_gets_the_spread_of_the_learning_years_only():
    d = releases(3000)
    d["forecast_1"], d["forecast_2"] = RNG.normal(size=len(d)) * 0.1, RNG.normal(size=len(d))
    wild = d.assign(forecast_1=np.where(d["day"] >= ex.FIRST, 99.0, d["forecast_1"]))
    pd.testing.assert_series_equal(ex.in_swings(d, 2), ex.in_swings(wild, 2))
    assert ex.in_swings(d, 2)[d["day"] < ex.FIRST].std() == pytest.approx(d.loc[d["day"] < ex.FIRST, "forecast_1"].std())


def test_the_bot_earns_more_only_with_forecasts_that_know_something(market, signal):
    score, ok, ivol = signal
    first, n = 300, 1500
    t, j = RNG.integers(first, 700, n), RNG.integers(0, market.shape[1], n)
    later = market.ao[t + pm.HORIZON, j] / market.ao[t, j] - 1
    d = pd.DataFrame({"day": market.days[t], "t": t, "j": j, "main": later / (ivol[t, j] * np.sqrt(pm.HORIZON)), "other": np.nan})
    r = ex.in_the_bot(market, ok, ivol, np.full(len(market.days), 0.02), score, d, market.days[first], times=2, workers=2)
    runs = r["runs"]
    assert r["times"] == 2 and set(runs) == {"without", "with", "other_version", "mixed_up", "index"} and r["from"] == f"{market.days[first]:%Y-%m-%d}"
    assert runs["with"]["per_year"] > max(runs["without"]["high"], runs["mixed_up"]["high"]) + 0.05
    assert runs["other_version"] == runs["without"]                        # no forecasts change nothing


@pytest.mark.parametrize("verdict, clean, runs, expected", [
    ("bestanden", 0.03, (10, 12, 9), True), ("nicht bestanden", 0.03, (10, 12, 9), False), ("bestanden", 0.01, (10, 12, 9), False),
    ("bestanden", 0.03, (10, 9.9, 9), False), ("bestanden", 0.03, (10, 12, 13), False)])
def test_when_an_own_account_is_worth_it(verdict, clean, runs, expected):
    r = {"main": 1, "verdict": verdict, "rows": [{"version": 1, "bought": "opening", "clean": {"ic": clean}}],
         "bot": {"runs": {k: {"per_year": v} for k, v in zip(("without", "with", "mixed_up"), runs)}}}
    assert ex.worth_an_account(r) is expected


# -------------------------------------------------------------- the order ----

@pytest.fixture
def steps(tmp_path, monkeypatch):
    """What train() does, without doing it."""
    done: list[str] = []
    monkeypatch.setattr(training, "STOP", tmp_path / "reading.stop")
    monkeypatch.setattr(reading, "STATE", tmp_path / "state.txt")
    monkeypatch.setattr(reading, "run", lambda years, log=print: done.append(f"read {years[0]}"))
    monkeypatch.setattr(reading, "worth_reading", lambda years: pd.DataFrame({"accession_no": ["a"]}))
    monkeypatch.setattr(reading, "finished", lambda: {"a"})
    monkeypatch.setattr(reading, "wait_until_free", lambda: None)
    monkeypatch.setattr(ex, "gate", lambda log: done.append("gate") or {"held": True})
    monkeypatch.setattr(ex, "run", lambda unread, log: done.append(f"exam {unread}"))
    monkeypatch.setattr(ex, "run_in_the_bot", lambda log: done.append("bot"))
    return done


def test_everything_in_its_order(steps):
    reading.train()
    assert steps == ["read 2012", "gate", "read 2022", "exam 0", "bot"] and reading.STATE.read_text(encoding="utf-8").endswith("fertig")


def test_the_hidden_years_stay_closed_if_the_gate_does_not_hold(steps, monkeypatch):
    monkeypatch.setattr(ex, "gate", lambda log: {"held": False})
    reading.train()
    assert steps == ["read 2012"] and "bleiben zu" in reading.STATE.read_text(encoding="utf-8")


@pytest.mark.parametrize("while_reading, expected", [("read 2012", ["read 2012"]), ("read 2022", ["read 2012", "gate", "read 2022"])])
def test_stops_when_asked(steps, monkeypatch, while_reading, expected):
    def read(years, log=print):
        steps.append(f"read {years[0]}")
        if steps[-1] == while_reading:
            training.STOP.touch()
    monkeypatch.setattr(reading, "run", read)
    reading.train()
    assert steps == expected
