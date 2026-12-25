"""The small trial: which notices it takes, and what its yardstick says about luck and about knowledge."""
import importlib.util
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.data import calendar
from src.model import press_exam
from src.runtime import jobs

spec = importlib.util.spec_from_file_location("trial_under_test", jobs.SCRIPTS / "try_other_releases.py")
trial = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trial)


def test_which_notices_are_asked_for():
    days = calendar.trading_days("2015-01-02", "2015-03-31")
    m = SimpleNamespace(days=days, ids=["A", "B"])
    ok = np.ones((len(days), 2), bool)
    ok[:, 1] = False                                             # B cannot be traded
    at = lambda i: days[i].tz_localize("America/New_York").tz_convert("UTC") + pd.Timedelta(hours=7)
    rows = [("res", "A", "2.02", 20), ("res", "A", "8.01", 20), ("same", "A", "8.01", 20), ("next", "A", "7.01", 21), ("before", "A", "7.01", 19), ("later", "A", "8.01", 22),
            ("boss", "A", "5.02", 30), ("two", "A", "7.01", 35), ("two", "A", "8.01", 35), ("shut", "B", "8.01", 30), ("gone", "C", "8.01", 30)]
    ev = pd.DataFrame([{"accession_no": a, "symbol": s, "item": i, "known_at": at(d)} for a, s, i, d in rows])
    d = trial.others(ev, m, ok)
    assert d["accession_no"].tolist() == ["later", "two"] and d["day"].tolist() == [days[22], days[35]]


def notices(n=6000, seed=4) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2013-01-02", "2021-11-30")
    y = rng.normal(0, 1, n)
    return pd.DataFrame({"kind": rng.choice(trial.KINDS, n), "effect": rng.integers(-2, 3, n), "size": rng.integers(0, 4, n), "day": days[np.sort(rng.integers(0, len(days), n))],
                         "y_20": y, "ret_20": y / 10, "late": y})


def test_luck_is_not_worth_the_big_reading():
    assert [trial.judge(notices(seed=s))["worth_reading_all"] for s in range(12)].count(True) <= 1


def test_knowledge_is():
    d = notices()
    d["effect"] = np.where(np.random.default_rng(5).random(len(d)) < 0.12, np.sign(d["y_20"]) * 2, d["effect"]).astype(int)
    r = trial.judge(d)
    assert r["worth_reading_all"] and r["main"]["ic"] > trial.LEAST_IC and abs(r["mixed_up"]["ic"]) < 0.03
    assert r["after"]["good"]["ret"] > 0 > r["after"]["bad"]["ret"] and sum(k["notices"] for k in r["kinds"].values()) == len(d)


@pytest.mark.parametrize("running, gate, result, over", [
    (False, None, None, False), (True, {"held": True}, {"bot": {}}, False), (False, {"held": True}, None, False), (False, {"held": True}, {"verdict": "bestanden"}, False),
    (False, {"held": True}, {"bot": {}}, True), (False, {"held": False}, None, True)])
def test_it_waits_for_the_exam(monkeypatch, running, gate, result, over):
    monkeypatch.setattr(trial.progress, "running", lambda lock: running)
    monkeypatch.setattr(press_exam, "load", lambda path: gate if path == press_exam.GATE else result)
    assert trial.training_over() is over
