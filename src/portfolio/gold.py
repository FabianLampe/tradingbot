"""Gold as a second leg beside the shares (config/gold.yaml).

Gold often rises when shares fall. The account holds it only while it trends up, and only so much of it
that it adds about the same risk at any time. It is bought completely with borrowed money (a CFD on gold),
so the shares and the index part of the account stay as they are without it.

The rules of the other strategies have gold = 0. src/portfolio/builder.py does not know about gold.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.german import number, percent
from src.portfolio import builder
from src.storage import db

SYMBOL = "GLD"                      # the largest gold ETF; its price stands for the price of gold
NAME = "Gold"


@dataclass
class Rules(builder.Rules):
    gold: float = 0.0               # yearly swing the gold adds to the account (0.06 = 6 %), 0 = no gold
    gold_most: float = 1.5          # never more than this part of the account
    gold_trend: bool = True         # only while gold is above its 200-day average
    gold_step: float = 0.25         # resized once it is this far off
    gold_margin: float = 0.05       # ESMA: 5 % margin for CFDs on gold

    @property
    def gold_reserve(self) -> float:
        """Cash tied up per unit of gold."""
        return self.gold_margin * self.margin_buffer


def prices(days: pd.DatetimeIndex) -> pd.DataFrame:
    """Opening and closing price, and the value traded per day (last quarter, known that morning)."""
    f = db.read_prices(SYMBOL)
    k = f["adj_close"] / f["close"]
    return pd.DataFrame({"ao": f["open"] * k, "ac": f["adj_close"],
                         "adv": (f["close"] * f["volume"]).rolling(63, min_periods=20).mean().shift(1)}).reindex(days)


def _above(close: pd.Series) -> pd.Series:
    """How far the price is above its 200-day average."""
    return close / close.rolling(200).mean() - 1


def wanted(close: pd.Series, rules: Rules) -> pd.Series:
    """Part of the account that belongs into gold, known on the morning of each day. A missing price counts as unchanged."""
    c = close.ffill()
    r = c.pct_change()
    swing = np.sqrt(252 * (0.6 * r.rolling(21).var() + 0.4 * r.rolling(126).var())).clip(lower=0.03)
    part = (rules.gold / swing).clip(upper=rules.gold_most)
    if rules.gold_trend:
        part = part.where(_above(c) > 0, 0.0)
    return part.shift(1).fillna(0.0)


def resize(now: float, want: float, rules: Rules) -> float:
    """New part of the account in gold: the current one as long as it is close enough."""
    return now if now > 0 and want > 0 and abs(want / now - 1) <= rules.gold_step else want


def why(close: pd.Series, now: float, new: float, rules: Rules) -> str:
    """The reason for an order in gold. `now` and `new`: parts of the account."""
    gap = float(_above(close.dropna()).iloc[-1])
    if new <= 0:
        return f"Gold ist unter seinen 200-Tage-Durchschnitt gefallen ({percent(gap)})"
    size = f"{percent(new, False, 0)} des Kontos auf Kredit, das trägt etwa {percent(rules.gold, False, 0)} Schwankung im Jahr bei"
    if now > 0:
        return f"Gold schwankt {'ruhiger' if new > now else 'stärker'} als zuvor: jetzt {size}"
    return f"Gold liegt {number(100 * gap, 1)} % über seinem 200-Tage-Durchschnitt: {size}"
