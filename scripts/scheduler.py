"""Läuft dauerhaft und startet alles zur richtigen Zeit. Mehr braucht der Bot nicht.

    python scripts/scheduler.py

  08:31 New York (meist 14:31 in Deutschland)   Morgenlauf, nur an Börsentagen
  16:45 New York (meist 22:45)                  Abendlauf, bei Problemen noch einmal um 18:00
  Samstag 10:00 Berlin                          Wochenlauf

War der Rechner aus, wird der verpasste Lauf beim Start nachgeholt. Jeder Lauf ist ein eigenes Programm:
Danach ist der Speicher wieder frei, und Änderungen am Code gelten ohne Neustart ab dem nächsten Lauf.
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
from src.runtime import jobs  # noqa: E402

NY = calendar.NY
# script, name, minutes after which a run is given up. The evening run must be over before its second try.
RUNS = {"morning": ("run_premarket.py", "Morgenlauf", 70), "evening": ("run_daily.py", "Abendlauf", 70),
        "weekly": ("run_weekly.py", "Wochenlauf", 300)}


def trading_today() -> bool:
    today = pd.Timestamp.now(tz=NY).tz_localize(None).normalize()
    return len(calendar.trading_days(today, today)) == 1


def run(what: str) -> bool:
    return jobs.start(*RUNS[what])


def morning() -> None:
    if trading_today():
        run("morning")


def evening() -> None:
    if trading_today():
        run("evening")


def evening_again() -> None:
    """Second try if the first one failed or prices were still missing."""
    if trading_today() and jobs.catch_up() == "evening":
        run("evening")


def catch_up() -> None:
    """Make up for missed runs. While an evening run is being made up, the time for the morning run may come."""
    done = set()
    while (missed := jobs.catch_up()) and missed not in done:
        done.add(missed)
        jobs.log(f"Verpassten Lauf nachholen: {RUNS[missed][1]}")
        if not run(missed):
            break


def main() -> None:
    s = BlockingScheduler(timezone=NY, job_defaults={"coalesce": True, "max_instances": 1})
    week = dict(day_of_week="mon-fri", timezone=NY)
    s.add_job(morning, CronTrigger(hour=8, minute=31, **week), id="Morgenlauf", misfire_grace_time=45 * 60)
    s.add_job(evening, CronTrigger(hour=16, minute=45, **week), id="Abendlauf", misfire_grace_time=4 * 3600)
    s.add_job(evening_again, CronTrigger(hour=18, minute=0, **week), id="Abendlauf, zweiter Versuch",
              misfire_grace_time=4 * 3600)
    s.add_job(run, CronTrigger(day_of_week="sat", hour=10, timezone="Europe/Berlin"), args=["weekly"], id="Wochenlauf",
              misfire_grace_time=24 * 3600)
    catch_up()
    jobs.log("Zeitplaner läuft (Strg+C beendet ihn)")
    s.start()


if __name__ == "__main__":
    try:
        with jobs.alone(jobs.SCHEDULER, "Der Zeitplaner läuft schon, ein zweiter wird nicht gebraucht."):
            main()
    except jobs.Busy as e:
        print(e)
