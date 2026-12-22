"""Läuft dauerhaft und startet alles zur richtigen Zeit. Mehr braucht der Bot nicht.

    python scripts/scheduler.py

  08:31 New York (meist 14:31 in Deutschland)   Morgenlauf, nur an Börsentagen
  16:45 New York (meist 22:45)                  Abendlauf, bei Problemen noch einmal um 18:00
  Samstag 10:00 Berlin                          Wochenlauf

War der Rechner aus, wird der verpasste Lauf beim Start nachgeholt.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
from apscheduler.schedulers.blocking import BlockingScheduler  # noqa: E402
from apscheduler.triggers.cron import CronTrigger  # noqa: E402

from src.data import calendar  # noqa: E402
from src.runtime import jobs, paper  # noqa: E402

NY = calendar.NY


def trading_today() -> bool:
    today = pd.Timestamp.now(tz=NY).tz_localize(None).normalize()
    return len(calendar.trading_days(today, today)) == 1


def morning() -> None:
    if trading_today():
        jobs.morning()


def evening() -> None:
    if trading_today():
        jobs.evening()


def evening_again() -> None:
    """Second try if the first one failed, e.g. because prices came late."""
    if trading_today() and paper.load_state().day != str(calendar.last_session().date()) and jobs.catch_up() == "evening":
        jobs.evening()


def main() -> None:
    s = BlockingScheduler(timezone=NY, job_defaults={"coalesce": True, "max_instances": 1})
    week = dict(day_of_week="mon-fri", timezone=NY)
    s.add_job(morning, CronTrigger(hour=8, minute=31, **week), id="Morgenlauf", misfire_grace_time=45 * 60)
    s.add_job(evening, CronTrigger(hour=16, minute=45, **week), id="Abendlauf", misfire_grace_time=4 * 3600)
    s.add_job(evening_again, CronTrigger(hour=18, minute=0, **week), id="Abendlauf, zweiter Versuch",
              misfire_grace_time=4 * 3600)
    s.add_job(jobs.weekly, CronTrigger(day_of_week="sat", hour=10, timezone="Europe/Berlin"), id="Wochenlauf",
              misfire_grace_time=24 * 3600)
    missed = jobs.catch_up()
    if missed:
        jobs.log(f"Verpassten Lauf nachholen: {'Morgenlauf' if missed == 'morning' else 'Abendlauf'}")
        getattr(jobs, missed)()
    jobs.log("Zeitplaner läuft (Strg+C beendet ihn)")
    s.start()


if __name__ == "__main__":
    try:
        with jobs.alone(jobs.SCHEDULER, "Der Zeitplaner läuft schon, ein zweiter wird nicht gebraucht."):
            main()
    except jobs.Busy as e:
        print(e)
