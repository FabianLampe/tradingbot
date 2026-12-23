"""A savings plan on top of the backtest: money that is paid in every month.

The backtest follows an account that is never topped up. Money paid in later joins it the
way a buyer joins a fund: from that morning on it earns what the account earns.
"""
from __future__ import annotations

import pandas as pd


def payments(days: pd.DatetimeIndex, stake: float, monthly: float) -> pd.Series:
    """Paid in at the opening of each day: the stake on the first day, the instalment on the first trading day of every month."""
    month = pd.Series(days.to_period("M"), days)
    paid = (month != month.shift()) * float(monthly)
    paid.iloc[0] += stake
    return paid


def invested(paid: pd.Series, daily: pd.DataFrame, lever: float) -> pd.Series:
    """The payments without the trading costs of putting them to work, at the average costs of the backtest.
    The costs of the first day are already part of its result."""
    bought = daily["long_size"] + daily["short_size"] + daily["x1"] + daily["x2"] / lever + daily.get("gold_size", 0.0) + daily.get("bitcoin_size", 0.0)
    fee = bought * daily["cost"].sum() / daily["traded"].sum()
    fee.iloc[0] = 0.0
    return paid * (1 - fee)


def account(ret: pd.Series, paid: pd.Series, begin: float = 0.0) -> pd.Series:
    """Value after each day, if it was worth `begin` before the first one."""
    price = (1 + ret).cumprod()
    return (begin + (paid / price.shift(fill_value=1.0)).cumsum()) * price
