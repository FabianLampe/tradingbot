"""Legs beside the shares that often go their own way: gold (config/gold.yaml) and Bitcoin (config/nasdaq.yaml).

The account holds such a leg only while it trends up, and only so much of it that it adds about the same risk at any
time. It is bought completely with borrowed money (a CFD), so the shares and the index part of the account stay as
they are without it. src/portfolio/builder.py does not know about these legs.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.german import number, percent
from src.storage import db


@dataclass(frozen=True)
class Extra:
    symbol: str                     # the ETF whose price stands for it, also its symbol in the paper account
    name: str                       # on the screen
    swing: float                    # yearly swing it adds to the account (0.06 = 6 %), 0 = none of it
    most: float                     # never more than this part of the account
    trend: bool                     # only while it is above its 200-day average
    step: float                     # resized once it is this far off
    margin: float                   # smallest deposit for a CFD on it, as a part of its value (ESMA)
    reserve: float                  # cash tied up per unit: the deposit and a buffer
    rate: float = 0.0               # yearly interest on top of the one for shares on credit
    fee: float | None = None        # one-way cost of a trade, None = like a share with the same turnover

    @property
    def key(self) -> str:
        """Its columns in the table of the simulator: `key` = gain per day, `key`_size = size after trading."""
        return self.name.lower()


def prices(symbol: str, days: pd.DatetimeIndex) -> pd.DataFrame:
    """Opening and closing price, and the value traded per day (last quarter, known that morning)."""
    f = db.read_prices(symbol)
    k = f["adj_close"] / f["close"]
    return pd.DataFrame({"ao": f["open"] * k, "ac": f["adj_close"],
                         "adv": (f["close"] * f["volume"]).rolling(63, min_periods=20).mean().shift(1)}).reindex(days)


def _above(close: pd.Series) -> pd.Series:
    """How far the price is above its 200-day average."""
    return close / close.rolling(200).mean() - 1


def wanted(close: pd.Series, e: Extra) -> pd.Series:
    """Part of the account that belongs into it, known on the morning of each day. A missing price counts as unchanged."""
    c = close.ffill()
    r = c.pct_change()
    swing = np.sqrt(252 * (0.6 * r.rolling(21).var() + 0.4 * r.rolling(126).var())).clip(lower=0.03)
    part = (e.swing / swing).clip(upper=e.most)
    if e.trend:
        part = part.where(_above(c) > 0, 0.0)
    return part.shift(1).fillna(0.0)


def resize(now: float, want: float, e: Extra) -> float:
    """New part of the account in it: the current one as long as it is close enough."""
    return now if now > 0 and want > 0 and abs(want / now - 1) <= e.step else want


def why(close: pd.Series, now: float, new: float, e: Extra) -> str:
    """The reason for an order in it. `now` and `new`: parts of the account."""
    gap = float(_above(close.dropna()).iloc[-1])
    if new <= 0:
        return f"{e.name} ist unter seinen 200-Tage-Durchschnitt gefallen ({percent(gap)})"
    size = f"{percent(new, False, 0)} des Kontos auf Kredit, das trägt etwa {percent(e.swing, False, 0)} Schwankung im Jahr bei"
    if now > 0:
        return f"{e.name} schwankt {'ruhiger' if new > now else 'stärker'} als zuvor: jetzt {size}"
    return f"{e.name} liegt {number(100 * gap, 1)} % über seinem 200-Tage-Durchschnitt: {size}"
