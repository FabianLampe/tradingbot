"""Gold as a second leg beside the shares (config/gold.yaml). It often rises when shares fall. See src/portfolio/extras.py.

The rules of the other strategies have gold = 0.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.portfolio import builder
from src.portfolio.extras import Extra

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
    def extras(self) -> tuple[Extra, ...]:
        """All legs beside the shares, also those this strategy does not use."""
        return (Extra(SYMBOL, NAME, self.gold, self.gold_most, self.gold_trend, self.gold_step, self.gold_margin,
                      self.gold_margin * self.margin_buffer),)
