"""What runs when: no two runs at once, nothing missed after the computer was off."""
import importlib.util
import json

import pandas as pd
import pytest

from src.portfolio import strategies
from src.runtime import daily, jobs, paper


@pytest.fixture
def bot(monkeypatch, tmp_path):
    """Log, lock, accounts and plans in an empty folder; messages are collected."""
    sent = []
    monkeypatch.setattr(jobs, "LOG", tmp_path / "bot.log")
    monkeypatch.setattr(jobs, "LOCK", tmp_path / "run.lock")
    monkeypatch.setattr(jobs.notify, "send", lambda text: sent.append(text))
    monkeypatch.setattr(daily, "LIVE", tmp_path)
    return sent


def at(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="America/New_York")


def decide(trade_day: str, decided: str, which=None) -> None:
    for s in which or strategies.ALL:
        paper.place_orders(trade_day, [{"symbol": "A", "action": "Kaufen", "value": 100.0}], at(decided).isoformat(), s.account)
        (daily.LIVE / s.plan).write_text(json.dumps({"trade_day": trade_day, "decided_at": at(decided).isoformat()}))


def settled(day: str, which=None) -> None:
    """The orders of the day are booked."""
    for s in which or strategies.ALL:
        paper.book(paper.State(day, 1000.0), {"day": day, "equity": 1000.0, "ret": 0.0, "cost": 0.0, "financing": 0.0, "pnl_long": 0.0,
                                              "pnl_short": 0.0, "pnl_core": 0.0, "long": 0.0, "short": 0.0, "core": 0.0, "moves": {}},
                   [{"id": o.id, "symbol": o.symbol, "status": "ausgeführt", "fill_price": 1.0, "fill_value": 0.0, "cost": 0.0}
                    for o in paper.open_orders(s.account).itertuples()], s.account)


def test_two_runs_at_once_are_refused(bot):
    ran = []
    with jobs.alone():
        assert jobs._guarded("Zweiter", lambda: ran.append(1)) is False
    assert not ran and "schon ein anderer Lauf" in bot[0]
    assert jobs._guarded("Danach", lambda: ran.append(1)) and ran == [1]


def test_a_second_scheduler_is_refused_but_runs_go_on(bot, tmp_path):
    with jobs.alone(tmp_path / "scheduler.lock", "läuft schon"):
        with pytest.raises(jobs.Busy, match="läuft schon"):
            with jobs.alone(tmp_path / "scheduler.lock", "läuft schon"):
                pass
        assert jobs._guarded("Morgenlauf", lambda: None)
    with jobs.alone(tmp_path / "scheduler.lock"):
        pass


def test_a_failure_is_reported_and_frees_the_lock(bot):
    def broken():
        raise ValueError("kaputt")
    assert jobs._guarded("Morgenlauf", broken) is False
    assert "kaputt" in bot[0] and "kaputt" in jobs.LOG.read_text(encoding="utf-8")
    with jobs.alone():
        pass


def test_the_morning_run_is_caught_up_until_shortly_before_the_open(bot):
    decide("2026-12-22", "2026-12-21 17:00")                              # only the provisional plan of the evening
    settled("2026-12-21")
    decide("2026-12-22", "2026-12-21 17:00")
    assert jobs.catch_up(at("2026-12-22 08:20")) is None                 # too early, the scheduler does it
    assert jobs.catch_up(at("2026-12-22 08:40")) == "morning"
    assert jobs.catch_up(at("2026-12-22 09:20")) is None                 # too late for the opening auction
    decide("2026-12-22", "2026-12-22 08:33", strategies.ALL[:1])
    assert jobs.catch_up(at("2026-12-22 08:50")) == "morning"            # the other strategies are still missing
    decide("2026-12-22", "2026-12-22 08:33")
    assert jobs.catch_up(at("2026-12-22 08:50")) is None                 # already done
    settled("2026-12-24")
    decide("2026-12-28", "2026-12-24 17:00")
    assert jobs.catch_up(at("2026-12-26 08:40")) is None                 # Saturday, Thursday is settled


def test_the_evening_run_is_caught_up_until_the_day_is_settled(bot):
    decide("2026-12-22", "2026-12-22 08:33")
    assert jobs.catch_up(at("2026-12-22 12:00")) is None                 # the market is still open
    assert jobs.catch_up(at("2026-12-22 19:00")) == "evening"            # first day ever, not settled yet
    settled("2026-12-21")
    assert jobs.catch_up(at("2026-12-23 07:00")) == "evening"            # came home a day later
    settled("2026-12-22", strategies.ALL[:1])
    assert jobs.catch_up(at("2026-12-23 07:00")) == "evening"            # one account is still open
    settled("2026-12-22")
    assert jobs.catch_up(at("2026-12-22 18:00")) == "evening"            # settled, but the new plans are missing
    decide("2026-12-23", "2026-12-22 17:00")
    assert jobs.catch_up(at("2026-12-23 07:00")) is None
    paper.place_orders("2026-12-22", [{"symbol": "A", "action": "Kaufen", "value": 100.0}], "vorher", strategies.SONNET.account)
    assert jobs.catch_up(at("2026-12-23 07:00")) == "evening"            # the guest's orders are waiting to be booked


def test_a_strategy_without_a_plan_gets_one_at_once(bot):
    decide("2026-12-22", "2026-12-22 08:33", strategies.ALL[:1])
    assert jobs.catch_up(at("2026-12-22 12:00")) == "evening"


def test_the_account_of_the_analyst_is_noticed_while_the_scheduler_runs(bot):
    decide("2026-12-22", "2026-12-22 08:33")
    assert jobs.catch_up(at("2026-12-22 12:00")) is None
    strategies.EXAM.write_text(json.dumps({"worth_an_account": True}), encoding="utf-8")
    assert jobs.catch_up(at("2026-12-22 12:00")) == "evening" and strategies.ALL[-1] is strategies.ANALYST


@pytest.mark.parametrize("code, ok, told", [("print('läuft')", True, []), ("raise SystemExit(1)", False, []),
                                            ("import os; os._exit(7)", False, ["abgestürzt (Code 7)"]),
                                            ("import time; time.sleep(60)", False, ["Minuten abgebrochen"])])
def test_every_run_is_a_program_of_its_own(bot, monkeypatch, tmp_path, capsys, code, ok, told):
    monkeypatch.setattr(jobs, "SCRIPTS", tmp_path)
    (tmp_path / "x.py").write_text(code, encoding="utf-8")
    assert jobs.start("x.py", "Abendlauf", 0.03 if "sleep" in code else 1) is ok
    assert len(bot) == len(told) and all(t in m for t, m in zip(told, bot))        # code 1: the job has reported it itself
    assert ("läuft" in capsys.readouterr().out) is ok


@pytest.mark.parametrize("missed, works, ran", [
    (["evening", "morning", None], True, ["evening", "morning"]),                   # the evening run ended after 08:30
    (["evening", "evening"], True, ["evening"]),                                    # a price is still missing: later
    (["evening", "morning"], False, ["evening"]), ([None], True, [])])
def test_the_scheduler_makes_up_for_everything_missed(bot, monkeypatch, missed, works, ran):
    spec = importlib.util.spec_from_file_location("scheduler_under_test", jobs.SCRIPTS / "scheduler.py")
    scheduler = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scheduler)
    started, queue = [], iter(missed)
    monkeypatch.setattr(jobs, "catch_up", lambda: next(queue))
    monkeypatch.setattr(scheduler, "run", lambda what: started.append(what) or works)
    scheduler.catch_up()
    assert started == ran
    assert all((jobs.SCRIPTS / script).exists() for script, _, _ in scheduler.RUNS.values())
