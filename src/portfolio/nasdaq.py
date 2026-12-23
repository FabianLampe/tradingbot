"""The fifth strategy (config/nasdaq.yaml): like Bot mit Gold, with three changes.

  Nasdaq-100   its index part follows the 100 largest companies of the technology exchange instead of the S&P 500
  sellers      its ranking also counts how many investors bet against a share (src/features/short_features.py)
  Bitcoin      a small second leg beside the gold, by the same rule (src/portfolio/extras.py)

Shares that many investors sell short are expensive to borrow, and often there are none left. This strategy looks for
exactly these shares, so it pays a fee that grows with the part sold short and leaves out the most crowded ones. The
rules of the other strategies have none of this.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from src.data import bitcoin as past
from src.features.panel import Market
from src.portfolio import extras, gold, hold
from src.portfolio.extras import Extra
from src.storage import db

INDEXES = {"SPY": "S&P 500", "QQQ": "Nasdaq-100"}         # ETF whose price stands for the index -> name of the index
SYMBOL = "IBIT"                     # the largest Bitcoin ETF, traded since 11 January 2024
NAME = "Bitcoin"
BESIDE = {gold.SYMBOL: gold.NAME, SYMBOL: NAME}           # all legs beside the shares: symbol -> name
FEE_FROM, FEE_MOST = 0.05, 0.50     # no extra fee below 5 % sold short, never more than 50 % a year


@dataclass
class Rules(hold.Rules):
    index: str = "SPY"              # the index part follows this ETF
    sellers: float = 0.0            # weight of the short sellers in the ranking, compared with all slow signals together
    crowded: float = np.inf         # no short sale of a share of which more than this part is sold short already
    borrow: float = 0.0             # yearly fee per unit sold short beyond FEE_FROM: 0.5 = 7.5 % a year at 20 % sold short
    coin: float = 0.0               # yearly swing Bitcoin adds to the account (0.03 = 3 %), 0 = no Bitcoin
    coin_most: float = 0.5          # never more than this part of the account
    coin_trend: bool = True         # only while Bitcoin is above its 200-day average
    coin_step: float = 0.25         # resized once it is this far off
    coin_margin: float = 0.5        # ESMA: 50 % margin for CFDs on crypto currencies
    coin_rate: float = 0.05         # interest on top of the one for shares on credit, together about 8 % beyond the money-market rate
    coin_fee: float = 0.003         # one-way cost of a trade, ten times that of an index ETF

    @property
    def extras(self) -> tuple[Extra, ...]:
        return *super().extras, Extra(SYMBOL, NAME, self.coin, self.coin_most, self.coin_trend, self.coin_step, self.coin_margin,
                                      self.coin_margin * self.margin_buffer, self.coin_rate, self.coin_fee)


def etf(rules: hold.Rules) -> str:
    """What the index part of a strategy buys, on the screen."""
    return INDEXES[getattr(rules, "index", "SPY")].replace(" ", "-") + "-ETF"


def follow(m: Market, symbol: str) -> Market:
    """The same market for a strategy whose index part follows another index."""
    if symbol == "SPY":
        return m
    f = db.read_prices(symbol)
    return replace(m, bench=pd.DataFrame({"ac": f["adj_close"], "ao": f["open"] * f["adj_close"] / f["close"]}).reindex(m.days))


def playable(score: np.ndarray, part: np.ndarray, rules: Rules) -> np.ndarray:
    """The scores of a day for choosing shares. Too crowded for a short sale: moved from the end of the ranking to its middle."""
    return np.where((part > rules.crowded) & (score < 0), np.float32(0), score)


def borrow_fee(part: np.ndarray, rules: Rules) -> np.ndarray:
    """Yearly fee for borrowing a share of which this part is sold short already. Unknown = no fee."""
    return np.clip(rules.borrow * (np.nan_to_num(part) - FEE_FROM), 0.0, FEE_MOST)


def bitcoin(days: pd.DatetimeIndex) -> pd.DataFrame:
    """Prices as in extras.prices. Before the ETF existed: Bitcoin itself at the opening and the close of the exchange."""
    now = extras.prices(SYMBOL, days)
    if not past.FILE.exists():                                # only the backtest looks back that far
        return now
    old, f = pd.read_parquet(past.FILE), db.read_prices(SYMBOL)
    first = f.index[0]
    old = old[old.index < first] * f.at[first, "adj_close"] / old.at[first, "ac"]
    return now.combine_first(old.reindex(days))[["ao", "ac", "adv"]]


def leg_prices(rules: Rules, days: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
    """Prices of all legs that a strategy uses: symbol -> table as in extras.prices."""
    return {e.symbol: bitcoin(days) if e.symbol == SYMBOL else extras.prices(e.symbol, days) for e in rules.extras if e.swing}
