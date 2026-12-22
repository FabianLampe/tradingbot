"""Reading headlines."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.features import news_features, text_rules
from src.features.text_rules import labels, rule_bits, target_move


@pytest.mark.parametrize("title, move, label", [
    ("Evercore ISI Adjusts Price Target on Monster Beverage to $52 From $95", 52 / 95 - 1, ["Kursziel gesenkt"]),
    ("Stifel Adjusts BRP Price Target to CA$88 From CA$68, Maintains Buy Rating", 88 / 68 - 1, ["Kursziel erhöht"]),
    ("Nvidia price target raised from $1,000 to $1,200 at KeyBanc", 0.2, ["Kursziel erhöht"]),
    ("Price Target Unchanged at $50 From $50", 0.0, []),
    ("Barclays Raises Price Target on Apple to $250", np.nan, ["Kursziel erhöht"]),
    ("Oil falls to $52 from $95", np.nan, []),
    (None, np.nan, [])])
def test_price_targets_are_read_by_their_numbers(title, move, label):
    assert target_move([title])[0] == pytest.approx(move, nan_ok=True)
    assert labels(rule_bits(pd.Series([title]))[0]) == label


def test_a_cut_target_is_bad_news_even_if_the_language_model_likes_it():
    titles = ["UBS Adjusts Price Target on Old Dominion to $90 From $100", "UBS Adjusts Price Target on Old Dominion to $150 From $100",
              "Morgan Stanley Downgrades Ally to Equalweight From Overweight, Adjusts PT to $44 From $43", "Company opens new plant"]
    news = pd.DataFrame({"title": titles, "flags": rule_bits(pd.Series(titles))})
    store = SimpleNamespace(tone=np.tile(np.array([[0.9, 0.1, 0.0]], np.float32), (4, 1)))       # always "good"
    tone = news_features.headline_tone(news, store, np.arange(4))
    assert tone == pytest.approx([-0.5, 1.0, 1 / 43 / 0.2 - 1, 0.8], abs=1e-4)


def test_every_rule_has_a_german_label():
    assert set(text_rules.PATTERNS) == set(text_rules.LABELS_DE)
