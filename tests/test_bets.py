"""The strategy with few big bets: who gets how much, never more than there is."""
import dataclasses

import numpy as np
import pytest

from src.explain import reasons
from src.portfolio import settings, simulator, strategies
from src.portfolio.builder import HORIZON, PREMIUM, SMALLEST_BET, Costs, Rules, bets, outlook, plan
from src.runtime import paper
from tests.test_paper import _replay
from tests.test_portfolio import _plan

RULES = settings.load(strategies.RISK.config).rules
FLAT = 0.15                                                     # yearly volatility of the index
N = 200


def _bets(score, ivol=0.01, held=(), rules=RULES, allowed=None):
    s = np.full(N, -5.0)
    s[:len(score)] = score
    h = np.zeros(N, bool)
    h[list(held)] = True
    v = np.full(N, 0.01)
    v[:len(score)] = ivol
    book, stakes = bets(s, np.ones(N, bool) if allowed is None else allowed, h, v, FLAT, rules)
    return dict(zip(book.tolist(), stakes.tolist()))


def test_a_very_sure_and_calm_share_gets_all_the_money():
    assert _bets([9.0, 8.0, 7.0], ivol=0.005) == {0: 1.0}


def test_a_stake_is_the_chosen_part_of_kellys_formula():
    got = _bets([1.0, 0.5], ivol=[0.03, 0.03])
    variance = HORIZON * (0.03 ** 2 + FLAT ** 2 / 252)
    assert got[0] == pytest.approx(RULES.bet * (1.0 * 0.03 + HORIZON * PREMIUM) / variance)
    assert got[1] == pytest.approx(RULES.bet * (0.5 * 0.03 + HORIZON * PREMIUM) / variance)
    twice = _bets([1.0, 0.5], ivol=[0.03, 0.03], rules=dataclasses.replace(RULES, bet=2 * RULES.bet))
    assert twice[0] == pytest.approx(2 * got[0])


def test_wild_shares_get_less_and_the_money_goes_to_the_best_first():
    calm, wild = _bets([1.5], ivol=0.012)[0], _bets([1.5], ivol=0.040)[0]
    assert calm > 3 * wild
    got = _bets(np.linspace(3.0, 2.0, 30), ivol=0.012)
    assert sum(got.values()) == pytest.approx(1.0) and len(got) <= RULES.names
    assert list(got) == list(range(len(got)))                                          # nobody is skipped
    assert min(got.values()) >= SMALLEST_BET


def test_a_share_is_kept_while_it_ranks_well_and_dropped_afterwards():
    score = np.linspace(1.2, 0.2, 60)
    good, bad = int(RULES.names * RULES.leave) - 1, int(RULES.names * RULES.leave)
    got = _bets(score, ivol=0.025, held=[good, bad])
    assert good in got and bad not in got
    assert list(got)[0] == good and 0 in got                                           # the rest goes to the best new one


def test_shares_without_an_expected_gain_or_enough_trade_are_never_bought():
    assert _bets([-3.0, -3.0], ivol=0.02) == {}
    allowed = np.ones(N, bool)
    allowed[0] = False
    assert 0 not in _bets([5.0, 1.0], allowed=allowed)


@pytest.mark.parametrize("vol", [0.09, 0.15, 0.30, 0.70])
@pytest.mark.parametrize("trend", [True, False])
@pytest.mark.parametrize("credit", [0.0, 0.6])
def test_never_more_credit_than_allowed(market, signal, vol, trend, credit):
    rules = dataclasses.replace(RULES, credit=credit)
    p = _plan(market, signal, vol=vol, trend=trend, rules=rules)
    long = p.weights.sum()
    assert p.weights.min() >= 0 and long <= 1 + 1e-9                                    # no shorts, shares never on credit
    assert p.index[0] + p.index[1] / rules.lever + long - 1 <= credit * (1 - rules.reserve) + 1e-9
    assert min(p.index) >= 0 and p.info["beta"] <= p.info["market"] + 1e-6


def test_credit_stays_limited_when_the_share_has_outgrown_the_account(market, signal):
    first = _plan(market, signal, rules=RULES)
    grown = first.weights * 1.3
    p = _plan(market, signal, hold=grown, rules=RULES)
    long = p.weights.sum()
    assert p.index[0] + p.index[1] / RULES.lever + long - 1 <= max(RULES.credit * (1 - RULES.reserve), long - 1) + 1e-9


def test_unchanged_situation_causes_no_trades(market, signal):
    a = _plan(market, signal, rules=RULES)
    b = _plan(market, signal, hold=a.weights, index=a.index, rules=RULES)
    assert np.abs(a.weights - b.weights).sum() < 1e-9 and np.abs(np.subtract(a.index, b.index)).sum() < 1e-6


def test_the_broad_strategy_does_not_know_about_bets(market, signal):
    """config/bot.yaml was frozen before the big bets existed; its rules must not contain any of them."""
    c = settings.load(strategies.BOT.config)
    assert c.rules.bet == c.rules.credit == 0.0 and c.rules == dataclasses.replace(c.rules, bet=0.0, credit=0.0)
    assert len(np.flatnonzero(_plan(market, signal, rules=c.rules).weights > 0)) == c.rules.names


def test_the_paper_account_books_big_bets_and_credit_like_the_simulator(market, signal):
    sim, own, state = _replay(market, signal, RULES, Costs(), 0.035, 380, 460)
    assert np.abs(own / sim - 1).max() < 0.01
    assert max(state.weights().values()) > 0.2


def test_planned_positions_are_what_is_held_plus_what_is_ordered(tmp_path):
    db = tmp_path / "p.sqlite"
    paper.book(paper.State("2026-03-02", 500.0, {"A": 200.0, "B": 50.0}),
               {"day": "2026-03-02", "equity": 500.0, "ret": 0, "cost": 0, "financing": 0, "pnl_long": 0, "pnl_short": 0, "pnl_core": 0,
                "long": 0, "short": 0, "core": 0, "moves": {}}, [], db)
    paper.place_orders("2026-03-03", [{"symbol": "A", "action": "Aufstocken", "value": 100.0},
                                      {"symbol": "B", "action": "Verkaufen", "value": -50.0},
                                      {"symbol": "C", "action": "Leerverkaufen", "value": -25.0}], "vorher", db)
    assert paper.planned(db) == pytest.approx({"A": 0.6, "C": -0.05})


def test_settings_of_the_risky_strategy(tmp_path):
    c = settings.load(strategies.RISK.config)
    assert c.rules.bet > 0 and c.rules.short_book == 0 and c.start_capital == settings.load(strategies.BOT.config).start_capital
    for wrong in ("bet_size: 1.5", "bet_size: -0.1", "max_credit: 3"):
        bad = tmp_path / "x.yaml"
        bad.write_text(wrong, encoding="utf-8")
        with pytest.raises(ValueError, match="bet_size"):
            settings.load(bad)


def test_the_size_of_a_bet_is_explained():
    gain, risk = outlook(np.array([2.0]), np.array([0.01]), FLAT)
    text = reasons.bet(0.53, gain[0], risk[0])
    assert text == "53 % des Kontos: erwartet +3,3 % in 40 Börsentagen, üblich sind Schwankungen von ±9 %"
    assert "Risiko" in reasons.bet_ended(0.01) and "besser bewertete" in reasons.bet_ended(0.30)
