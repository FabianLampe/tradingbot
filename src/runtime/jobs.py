"""What runs when. Used by the scripts and by the scheduler."""
from __future__ import annotations

import os
import sys
import traceback
import warnings as py_warnings
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import pandas as pd

import config
from src import machine
from src.data import calendar, listings, refresh
from src.explain import analyst
from src.portfolio import strategies
from src.runtime import daily, notify, paper

LOG = config.JOURNAL_DIR / "bot.log"
LOCK = config.JOURNAL_DIR / "run.lock"
SCHEDULER = config.JOURNAL_DIR / "scheduler.lock"


def log(msg: str) -> None:
    print(msg, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg.strip()}\n")


class Busy(RuntimeError):
    """Another program is already doing this."""


@contextmanager
def alone(lock: Path | None = None, busy: str = "es läuft gerade schon ein anderer Lauf"):
    """Only one run at a time, even across programs: two would overwrite each other's orders."""
    with (lock or LOCK).open("a+") as f:
        f.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise Busy(busy) from None
        try:
            yield
        finally:
            if os.name == "nt":
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


def _guarded(name: str, job) -> bool:
    """Run a job; a failure is logged and reported, the scheduler lives on."""
    py_warnings.filterwarnings("ignore")
    machine.stay_in_background()
    log(f"{name} gestartet")
    try:
        with alone():
            job()
        log(f"{name} fertig")
        return True
    except Exception as e:  # noqa: BLE001
        log(f"{name} FEHLGESCHLAGEN: {type(e).__name__}: {e}")
        with LOG.open("a", encoding="utf-8") as f:
            traceback.print_exc(file=f)
        notify.send(f"⚠️ {name} fehlgeschlagen: {e}")
        return False


def morning(update: bool = True, comments: bool = True) -> bool:
    """Orders for the next opening auction, with the news of the night."""
    def job() -> None:
        analyst.unload()                         # free the graphics card
        plans = daily.run(log, update)
        if not plans:
            return
        notify.send("\n\n".join(notify.orders_text(s, plan) for s, plan in plans))
        if comments:
            r = pd.read_parquet(daily.LIVE / "ranking.parquet").rename(
                columns={"f:day_5": "day_5", "f:day_21": "day_21"})
            analyst.review(r, pd.read_parquet(daily.LIVE / "news.parquet"), plans[0][1]["trade_day"], log=log)
    return _guarded("Morgenlauf", job)


def evening(update: bool = True) -> bool:
    """Settle the day and prepare a provisional plan in case tomorrow's run fails."""
    def job() -> None:
        analyst.unload()
        if daily.run(log, update):
            notify.send("\n\n".join(notify.account_text(s) for s in strategies.ALL))
    return _guarded("Abendlauf", job)


def weekly() -> bool:
    """New tickers, new companies and the less traded ones: once a week is enough."""
    def job() -> None:
        try:
            listings.update(log)
        except Exception as e:  # noqa: BLE001  the prices are more important
            log(f"  ! Firmenregister nicht abgeglichen: {type(e).__name__}: {e}")
        refresh.update_all(daily.held(), everything=True, log=log)
    return _guarded("Wochenlauf", job)


def catch_up(now: pd.Timestamp | None = None) -> str | None:
    """Which job was missed while the computer was off?"""
    now = pd.Timestamp.now(tz=calendar.NY) if now is None else now.tz_convert(calendar.NY)
    today = now.tz_localize(None).normalize()
    minutes = now.hour * 60 + now.minute
    is_open_day = len(calendar.trading_days(today, today)) == 1
    plans = {s: daily.last_plan(s) for s in strategies.ALL}
    if is_open_day and 8 * 60 + 30 <= minutes < 9 * 60 + 15:
        since = now.normalize() + pd.Timedelta(hours=8, minutes=30)
        done = all(p and p["trade_day"] == str(today.date()) and pd.Timestamp(p["decided_at"]) >= since for p in plans.values())
        return None if done else "morning"
    last = str(calendar.last_session(now).date())

    def behind(s: strategies.Strategy) -> bool:
        day, orders = paper.load_state(s.account).day, paper.open_orders(s.account)
        return day < last if day else len(orders) > 0 and orders["trade_day"].min() <= last

    return "evening" if any(p is None or behind(s) for s, p in plans.items()) else None


def main(job, description: str) -> None:
    import argparse
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--ohne-aktualisierung", action="store_true", help="vorhandene Daten benutzen, nichts laden")
    a = ap.parse_args()
    sys.exit(0 if job(update=not a.ohne_aktualisierung) else 1)
