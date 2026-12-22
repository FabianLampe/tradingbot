"""NYSE trading calendar and the one timing rule the whole bot relies on.

Decision rule
-------------
Every trade is decided on trading day `t` at 08:30 New York time and filled at
the opening auction of the same day (09:30). A decision may therefore use

  * prices up to the close of the previous trading day, and
  * news that was public before 08:30 on day `t`.

`decision_day()` maps the moment a news item became public to the first
decision that is allowed to see it. Items that only carry a calendar date (no
clock time) are treated as published at the very end of that date, so they are
usable on the *next* trading day at the earliest.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

NY = "America/New_York"
DECISION_HOUR, DECISION_MINUTE = 8, 30


def _easter(year: int) -> pd.Timestamp:
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month, day = divmod(h + l - 7 * m + 114, 31)
    return pd.Timestamp(year, month, day + 1)


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> pd.Timestamp:
    first = pd.Timestamp(year, month, 1)
    return first + pd.Timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))


def _observed(d: pd.Timestamp) -> pd.Timestamp:
    if d.weekday() == 5:
        return d - pd.Timedelta(days=1)
    if d.weekday() == 6:
        return d + pd.Timedelta(days=1)
    return d


# One-off full-day closures (storms, days of mourning).
_SPECIAL = {pd.Timestamp(d) for d in
            ("2012-10-29", "2012-10-30", "2018-12-05", "2025-01-09")}


@lru_cache(maxsize=None)
def nyse_holidays(year: int) -> frozenset:
    days = {
        _nth_weekday(year, 1, 0, 3),                       # Martin Luther King Jr.
        _nth_weekday(year, 2, 0, 3),                       # Presidents' Day
        _easter(year) - pd.Timedelta(days=2),              # Good Friday
        _nth_weekday(year, 9, 0, 1),                       # Labor Day
        _nth_weekday(year, 11, 3, 4),                      # Thanksgiving
        _observed(pd.Timestamp(year, 7, 4)),
        _observed(pd.Timestamp(year, 12, 25)),
    }
    last_may = pd.Timestamp(year, 5, 31)                   # Memorial Day
    days.add(last_may - pd.Timedelta(days=last_may.weekday()))
    if year >= 2022:
        days.add(_observed(pd.Timestamp(year, 6, 19)))     # Juneteenth
    new_year = pd.Timestamp(year, 1, 1)
    if new_year.weekday() != 5:                            # Saturday: not observed
        days.add(_observed(new_year))
    return frozenset(days | {d for d in _SPECIAL if d.year == year})


def trading_days(start, end) -> pd.DatetimeIndex:
    """All NYSE trading days in [start, end]."""
    days = pd.bdate_range(start, end)
    hol = set().union(*(nyse_holidays(y) for y in range(days[0].year, days[-1].year + 1))) \
        if len(days) else set()
    return days[~days.isin(list(hol))]


def next_trading_day(d, include_today: bool = False) -> pd.Timestamp:
    d = pd.Timestamp(d).normalize()
    start = d if include_today else d + pd.Timedelta(days=1)
    return trading_days(start, start + pd.Timedelta(days=12))[0]


def last_session(now=None) -> pd.Timestamp:
    """The last trading day whose closing prices are final."""
    now = pd.Timestamp.now(tz=NY) if now is None else pd.Timestamp(now).tz_convert(NY)
    today = now.tz_localize(None).normalize()
    if now.hour * 60 + now.minute < 16 * 60 + 20:
        today -= pd.Timedelta(days=1)
    return trading_days(today - pd.Timedelta(days=12), today)[-1]


def next_open(now=None) -> pd.Timestamp:
    """The next trading day whose opening auction can still be reached."""
    now = pd.Timestamp.now(tz=NY) if now is None else pd.Timestamp(now).tz_convert(NY)
    today = now.tz_localize(None).normalize()
    late = now.hour * 60 + now.minute >= 9 * 60 + 27
    return next_trading_day(today, include_today=not late)


def decision_day(known_at_utc: pd.Series, date_only: pd.Series,
                 days: pd.DatetimeIndex) -> pd.Series:
    """First trading day in `days` whose decision may use each item.

    known_at_utc : tz-aware UTC timestamps (for date-only items: that date).
    date_only    : True where only a calendar date is known.
    Items newer than the last entry of `days` map to NaT.
    """
    known = pd.DatetimeIndex(pd.to_datetime(known_at_utc, utc=True))
    local = known.tz_convert(NY)
    cutoff = pd.Timedelta(hours=DECISION_HOUR, minutes=DECISION_MINUTE)
    wall = local.tz_localize(None)
    # earliest calendar day whose 08:30 lies after publication
    ready = wall.normalize() + np.where(wall - wall.normalize() < cutoff,
                                        pd.Timedelta(0), pd.Timedelta(days=1))
    # date-only items: the stated date itself, never converted between zones
    stated = known.tz_localize(None).normalize() + pd.Timedelta(days=1)
    only = np.asarray(date_only, dtype=bool)
    ready = pd.DatetimeIndex(np.where(only, stated.values, pd.DatetimeIndex(ready).values))
    pos = days.searchsorted(ready, side="left")
    out = np.full(len(known), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    ok = pos < len(days)
    out[ok] = days.values.astype("datetime64[ns]")[pos[ok]]
    return pd.Series(out, index=getattr(known_at_utc, "index", None))
