"""The savings plan: money paid in later must earn exactly what the account earns from then on."""
import numpy as np
import pandas as pd
import pytest

from src.portfolio import savings

DAYS = pd.bdate_range("2015-01-02", "2016-03-31")
RET = pd.Series(np.random.default_rng(3).normal(0.0005, 0.01, len(DAYS)), DAYS)


def test_payments_arrive_on_the_first_trading_day_of_every_month():
    paid = savings.payments(DAYS, 1000, 100)
    got = paid[paid > 0]
    assert len(got) == 15 and got.iloc[0] == 1100 and (got.iloc[1:] == 100).all() and paid.sum() == 2500
    assert not got.index.to_period("M").duplicated().any()
    assert all(d == DAYS[DAYS.to_period("M") == d.to_period("M")][0] for d in got.index)


@pytest.mark.parametrize("stake, monthly, begin", [(1000, 100, 0), (0, 100, 0), (1000, 0, 0), (0, 50, 777)])
def test_the_account_equals_one_that_is_played_day_by_day(stake, monthly, begin):
    paid = savings.payments(DAYS, stake, monthly)
    value, expected = float(begin), []
    for r, p in zip(RET, paid):
        value = (value + p) * (1 + r)
        expected.append(value)
    np.testing.assert_allclose(savings.account(RET, paid, begin), expected)


def test_investing_a_payment_costs_what_trading_costs():
    daily = pd.DataFrame({"long_size": 0.3, "short_size": 0.4, "x1": 0.1, "x2": 1.5, "cost": 0.0001, "traded": 0.1}, DAYS)
    paid = savings.payments(DAYS, 1000, 100)
    lost = paid - savings.invested(paid, daily, 3.0)
    assert lost.iloc[0] == 0 and lost[paid > 0].iloc[1] == pytest.approx(100 * 1.3 * 0.001)
