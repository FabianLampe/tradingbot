"""What runs when: no two runs at once, nothing missed after the computer was off."""
import pandas as pd
import pytest

from src.runtime import daily, jobs, paper


@pytest.fixture
def bot(monkeypatch, tmp_path):
    """Log, lock, account and plan in an empty folder; messages are collected."""
    sent = []
    monkeypatch.setattr(jobs, "LOG", tmp_path / "bot.log")
    monkeypatch.setattr(jobs, "LOCK", tmp_path / "run.lock")
    monkeypatch.setattr(jobs.notify, "send", lambda text: sent.append(text))
    monkeypatch.setattr(daily, "LIVE", tmp_path)
    (tmp_path / "today.json").write_text("{}")
    world = {"state": paper.State(None, 1000.0), "orders": pd.DataFrame(), "sent": sent}
    monkeypatch.setattr(paper, "load_state", lambda *a: world["state"])
    monkeypatch.setattr(paper, "open_orders", lambda *a: world["orders"])
    return world


def at(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="America/New_York")


def orders(trade_day: str, decided: str) -> pd.DataFrame:
    return pd.DataFrame({"trade_day": [trade_day], "decided_at": [at(decided).isoformat()]})


def test_two_runs_at_once_are_refused(bot):
    ran = []
    with jobs.alone():
        assert jobs._guarded("Zweiter", lambda: ran.append(1)) is False
    assert not ran and "schon ein anderer Lauf" in bot["sent"][0]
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
    assert "kaputt" in bot["sent"][0] and "kaputt" in jobs.LOG.read_text(encoding="utf-8")
    with jobs.alone():
        pass


def test_the_morning_run_is_caught_up_until_shortly_before_the_open(bot):
    bot["orders"] = orders("2026-12-22", "2026-12-21 17:00")            # only the provisional plan of the evening
    bot["state"].day = "2026-12-21"
    assert jobs.catch_up(at("2026-12-22 08:20")) is None                 # too early, the scheduler does it
    assert jobs.catch_up(at("2026-12-22 08:40")) == "morning"
    assert jobs.catch_up(at("2026-12-22 09:20")) is None                 # too late for the opening auction
    bot["orders"] = orders("2026-12-22", "2026-12-22 08:33")
    assert jobs.catch_up(at("2026-12-22 08:50")) is None                 # already done
    bot["state"].day = "2026-12-24"
    assert jobs.catch_up(at("2026-12-26 08:40")) is None                 # Saturday, Thursday is settled


def test_the_evening_run_is_caught_up_until_the_day_is_settled(bot):
    bot["orders"] = orders("2026-12-22", "2026-12-22 08:33")
    assert jobs.catch_up(at("2026-12-22 12:00")) is None                 # the market is still open
    assert jobs.catch_up(at("2026-12-22 19:00")) == "evening"            # first day ever, not settled yet
    bot["state"].day = "2026-12-21"
    assert jobs.catch_up(at("2026-12-23 07:00")) == "evening"            # came home a day later
    bot["state"].day = "2026-12-22"
    assert jobs.catch_up(at("2026-12-23 07:00")) is None
