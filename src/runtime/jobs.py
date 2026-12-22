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
        d = daily.run(log, update)
        if d is None:
            return
        notify.send(notify.orders_text(d))
        if comments:
            r = pd.read_parquet(daily.LIVE / "ranking.parquet").rename(
                columns={"f:day_5": "day_5", "f:day_21": "day_21"})
            analyst.review(r, pd.read_parquet(daily.LIVE / "news.parquet"), d["trade_day"], log=log)
    return _guarded("Morgenlauf", job)


def evening(update: bool = True) -> bool:
    """Settle the day and prepare a provisional plan in case tomorrow's run fails."""
    def job() -> None:
        analyst.unload()
        if daily.run(log, update) is not None:
            notify.send(notify.account_text())
    return _guarded("Abendlauf", job)


def weekly() -> bool:
    """New tickers, new companies and the less traded ones: once a week is enough."""
    def job() -> None:
        try:
            listings.update(log)
        except Exception as e:  # noqa: BLE001  the prices are more important
            log(f"  ! Firmenregister nicht abgeglichen: {type(e).__name__}: {e}")
        refresh.update_all(tuple(paper.load_state().positions), everything=True, log=log)
    return _guarded("Wochenlauf", job)


def catch_up(now: pd.Timestamp | None = None) -> str | None:
    """Which job was missed while the computer was off?"""
    now = pd.Timestamp.now(tz=calendar.NY) if now is None else now.tz_convert(calendar.NY)
    today = now.tz_localize(None).normalize()
    minutes = now.hour * 60 + now.minute
    orders = paper.open_orders()
    is_open_day = len(calendar.trading_days(today, today)) == 1
    if is_open_day and 8 * 60 + 30 <= minutes < 9 * 60 + 15:
        done = len(orders) and orders["trade_day"].iloc[0] == str(today.date()) \
            and pd.Timestamp(orders["decided_at"].iloc[0]) >= now.normalize() + pd.Timedelta(hours=8, minutes=30)
        return None if done else "morning"
    state = paper.load_state()
    last = str(calendar.last_session(now).date())
    behind = (state.day is not None and state.day < last) or \
        (state.day is None and len(orders) and orders["trade_day"].min() <= last)
    return "evening" if behind or not (daily.LIVE / "today.json").exists() else None


def main(job, description: str) -> None:
    import argparse
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--ohne-aktualisierung", action="store_true", help="vorhandene Daten benutzen, nichts laden")
    a = ap.parse_args()
    sys.exit(0 if job(update=not a.ohne_aktualisierung) else 1)
