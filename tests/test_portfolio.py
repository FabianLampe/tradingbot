import dataclasses

import numpy as np
import pandas as pd
import pytest

from src.portfolio import settings, simulator
from src.portfolio.builder import Costs, Rules, inner_weights, market_exposure, pick, plan


def _plan(market, signal, t=500, hold=None, index=(0.0, 0.0), vol=0.15, trend=True, rules=Rules()):
    score, ok, ivol = signal
    r = np.zeros(market.shape, np.float32)
    r[1:] = np.nan_to_num(market.ac[1:] / market.ac[:-1] - 1)
    spy = market.bench["ac"].pct_change().fillna(0).to_numpy()
    hold = np.zeros(market.shape[1]) if hold is None else hold
    return plan(score[t], ok[t], hold, index, r[t - 252:t], spy[t - 252:t], ivol[t], market.sector,
                market.adv[t], vol, trend, rules)


@pytest.mark.parametrize("dial", [0.5, 1.0, 1.5, 2.0])
@pytest.mark.parametrize("vol", [0.09, 0.15, 0.30, 0.70])
@pytest.mark.parametrize("lever", [2.0, 3.0])
def test_plan_never_needs_more_cash_than_there_is(market, signal, dial, vol, lever):
    rules = Rules(dial=dial, lever=lever)
    p = _plan(market, signal, vol=vol, rules=rules)
    long, short = p.weights[p.weights > 0].sum(), -p.weights[p.weights < 0].sum()
    assert p.index[0] + p.index[1] / lever + long + rules.reserve * short <= 1 + 1e-9
    assert long <= rules.long_book + 1e-9 and short <= rules.short_book + 1e-9
    assert min(p.index) >= 0 and p.info["beta"] <= rules.max_beta + 1e-6


def test_books_hold_the_best_and_worst_ranked_shares(market, signal):
    score, ok, ivol = signal
    p = _plan(market, signal)
    longs, shorts = np.flatnonzero(p.weights > 0), np.flatnonzero(p.weights < 0)
    assert len(longs) == len(shorts) == Rules().names
    assert score[500, longs].min() > np.median(score[500]) > score[500, shorts].max()
    assert (market.adv[500, np.r_[longs, shorts]] >= Rules().min_adv).all()
    assert (ivol[500, shorts] <= Rules().short_max_vol).all()
    assert np.bincount(market.sector[longs]).max() <= round(Rules().sector_max * Rules().names)


def test_market_exposure_falls_with_risk_and_below_trend():
    r = Rules()
    assert market_exposure(0.15, True, r) == pytest.approx(r.dial)
    assert market_exposure(0.30, True, r) == pytest.approx(r.dial / 2)
    assert market_exposure(0.30, False, r) == pytest.approx(r.dial / 4)
    assert market_exposure(0.05, True, r) <= r.max_beta


def test_a_share_stays_until_its_rank_drops_clearly():
    rules = Rules(names=5, leave=3.0, sector_max=1.0)
    score = np.arange(100, 0, -1, dtype=float)
    allowed, sector = np.ones(100, bool), np.zeros(100, int)
    held = np.zeros(100, bool)
    held[[12, 40]] = True                     # rank 13 is still fine, rank 41 is not
    book = pick(score, allowed, held, sector, rules)
    assert 12 in book and 40 not in book and len(book) == 5


def test_calm_shares_weigh_more_and_no_share_dominates():
    w = inner_weights(np.arange(4), np.array([0.01, 0.02, 0.04, 0.04]))
    assert w.sum() == pytest.approx(1) and w[0] > w[1] > w[2] == pytest.approx(w[3])


def test_unchanged_situation_causes_no_trades(market, signal):
    a = _plan(market, signal)
    b = _plan(market, signal, hold=a.weights, index=a.index)
    assert np.abs(a.weights - b.weights).sum() < 1e-9
    assert np.abs(np.subtract(a.index, b.index)).sum() < 1e-6


def test_simulator_does_not_look_ahead(market, signal):
    """Changing all prices after a day must not change any decision up to that day."""
    score, ok, ivol = signal
    cut = 420
    other = dataclasses.replace(market, ao=market.ao.copy(), ac=market.ac.copy(), bench=market.bench.copy())
    other.ao[cut + 1:] *= 1.7
    other.ac[cut:] *= 0.6
    other.bench.iloc[cut + 1:] *= 0.5
    rf = np.full(len(market.days), 0.03)
    plans = []
    for m in (market, other):
        seen = {}
        simulator.simulate(m, score, ok, ivol, 300, 440, weekday=None, rf=rf,
                           on_plan=lambda t, p, s=seen: s.__setitem__(t, p.weights.copy()))
        plans.append(seen)
    for t in range(300, cut + 1):
        assert np.array_equal(plans[0][t], plans[1][t]), t


def test_costs_are_charged_exactly(market, signal):
    score, ok, ivol = signal
    rf = np.full(len(market.days), 0.03)
    # rates chosen so that every kind of interest cancels out, also on the small credit after a gap
    free = Costs(fin_long=-0.03, fin_short=0.03, etf_fee=0, lev_fee_2x=-0.03, lev_fee_3x=-0.06, index_bps=0,
                 spread_mult=0)
    dear = dataclasses.replace(free, spread_mult=1.0)
    a = simulator.simulate(market, score, ok, ivol, 300, 330, free, weekday=None, rf=rf).daily
    b = simulator.simulate(market, score, ok, ivol, 300, 330, dear, weekday=None, rf=rf).daily
    assert a["cost"].abs().max() == 0 and a["financing"].abs().max() < 1e-12
    assert b["cost"].iloc[0] > 0 and b["ret"].iloc[0] == pytest.approx(a["ret"].iloc[0] - b["cost"].iloc[0])


def test_weekly_trading_uses_the_first_open_day():
    days = pd.DatetimeIndex(["2024-05-24", "2024-05-28", "2024-05-29", "2024-05-31", "2024-06-03", "2024-06-04"])
    assert simulator.trade_days(days, 0).tolist() == [True, True, False, False, True, False]
    assert simulator.trade_days(days, None).all()


def test_settings_file_is_valid_and_wrong_values_are_refused(tmp_path):
    s = settings.load()
    assert s.rules.names >= 5 and 0 < s.rules.dial <= 3.0
    bad = tmp_path / "bot.yaml"
    bad.write_text("risk_level: 9", encoding="utf-8")
    with pytest.raises(ValueError):
        settings.load(bad)
