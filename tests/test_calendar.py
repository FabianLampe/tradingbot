import numpy as np
import pandas as pd
import pytest

import config
from src.data import calendar

DAYS = calendar.trading_days("2024-01-01", "2024-12-31")


def when(stamp: str, date_only: bool = False):
    return calendar.decision_day(pd.Series([pd.Timestamp(stamp, tz="UTC")]), pd.Series([date_only]), DAYS).iloc[0]


@pytest.mark.parametrize("utc, expected", [
    ("2024-06-04 12:29", "2024-06-04"),      # 08:29 in New York, summer time
    ("2024-06-04 12:30", "2024-06-05"),      # 08:30: too late for this morning's decision
    ("2024-01-10 13:29", "2024-01-10"),      # the same in winter time
    ("2024-01-10 13:30", "2024-01-11"),
    ("2024-06-07 21:00", "2024-06-10"),      # Friday evening -> Monday
    ("2024-07-03 23:00", "2024-07-05"),      # Independence Day in between
])
def test_news_is_used_only_after_it_was_public(utc, expected):
    assert when(utc) == pd.Timestamp(expected)


def test_items_without_clock_time_wait_for_the_next_day():
    assert when("2024-06-04", True) == pd.Timestamp("2024-06-05")
    assert when("2024-06-07", True) == pd.Timestamp("2024-06-10")


def test_items_after_the_last_known_day_are_not_used():
    assert pd.isna(when("2025-01-02 12:00"))


def test_calendar_matches_real_trading_days():
    path = config.PRICES_DIR / "SPY.parquet"
    if not path.exists():
        pytest.skip("no price history on this computer")
    real = pd.read_parquet(path).index
    real = real[real >= "2012-01-01"]
    ours = calendar.trading_days("2012-01-01", real.max())
    assert list(ours.difference(real)) == [] and list(real.difference(ours)) == []
    assert np.all(np.diff(ours.values).astype("timedelta64[D]").astype(int) <= 5)
