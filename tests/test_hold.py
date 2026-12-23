"""Shares for the long run (config/langfristig.yaml): when they stay, when they are sold, and what the reasons say."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.explain import headlines, reasons, review
from src.features.text_rules import rule_bits
from src.portfolio import hold, simulator
from src.portfolio.builder import Costs
from src.portfolio.hold import DOWNGRADE, GLOOM, OUTLOOK, SLUMP, Rules
from src.runtime import daily, paper

RULES = Rules(own=0.7, names=15, short_book=0.0, long_min=0.0)
START, STOP = 300, 500


def ask(score, held=(), news=(), resting=(), index=(0.0, 0.0), vol=0.12, up=True, rules=RULES, size=0.04):
    """One plan for 400 equally liquid companies; company 0 ranks best. `held`: number -> part of the account."""
    n, rng = len(score), np.random.default_rng(1)
    hold_ = np.zeros(n)
    for j in held:
        hold_[j] = held[j] if isinstance(held, dict) else size
    bad, rest = np.zeros(n, np.uint8), np.zeros(n, bool)
    for j in news:
        bad[j] = DOWNGRADE
    rest[list(resting)] = True
    f = rng.normal(0, 0.01, 252)
    past = f[:, None] + rng.normal(0, 0.01, (252, n))
    return hold.plan(score, np.ones(n, bool), hold_, index, past, f, np.full(n, 0.02), np.arange(n) % 10, np.full(n, 1e8), vol, up, rules, bad, rest)


@pytest.fixture
def score():
    return -np.arange(400, dtype=np.float32)


def test_it_starts_with_the_best_shares_in_equal_parts(score):
    p = ask(score)
    assert np.flatnonzero(p.weights).tolist() == list(range(15)) and np.allclose(p.weights[:15], 0.7 / 15)
    assert p.index == pytest.approx((0.0, 0.9))                          # the other 30 % in the ETF with 3x leverage
    assert p.info["long"] == pytest.approx(0.7) and p.info["short"] == 0 and (p.weights >= 0).all()


def test_a_share_stays_in_the_better_half_and_goes_when_it_leaves_it(score):
    p = ask(score, held=[190, 210])
    assert p.weights[190] == pytest.approx(0.04) and p.weights[210] == 0                 # untouched, although 189 are better
    assert (p.weights > 0).sum() == 15


@pytest.mark.parametrize("j, stays", [(10, True), (75, True), (85, False), (190, False)])
def test_bad_news_only_sell_a_share_that_is_not_among_the_best_fifth(score, j, stays):
    assert ask(score, held=[j]).weights[j] > 0
    assert (ask(score, held=[j], news=[j]).weights[j] > 0) == stays
    assert ask(score, held=[j], news=[j], rules=replace(RULES, strict=1.0)).weights[j] > 0       # news do not matter
    assert ask(score, held=[j], news=[j], rules=replace(RULES, strict=0.0)).weights[j] == 0      # they always do
    assert hold.because_of_news(j / 400, DOWNGRADE, RULES) == (not stays) and not hold.because_of_news(j / 400, 0, RULES)
    assert not hold.because_of_news(0.6, DOWNGRADE, RULES) and not hold.because_of_news(np.inf, DOWNGRADE, RULES)      # the rank alone was enough


def test_nothing_is_bought_on_bad_news_or_soon_after_it_was_sold(score):
    p = ask(score, news=[0, 3], resting=[1, 5])
    assert not p.weights[[0, 1, 3, 5]].any() and (p.weights > 0).sum() == 15


def test_no_sector_dominates(score):
    n = len(score)
    p = hold.plan(score, np.ones(n, bool), np.zeros(n), (0.0, 0.0), np.random.default_rng(0).normal(0, .01, (252, n)), np.zeros(252) + 1e-3 * np.arange(252) % 7e-3,
                  np.full(n, 0.02), np.arange(n) // 40, np.full(n, 1e8), 0.12, True, RULES, np.zeros(n, np.uint8), np.zeros(n, bool))
    assert np.bincount(np.arange(n) // 40, p.weights > 0).max() == round(RULES.sector_max * RULES.names)
    full = ask(score, held=[100, 110, 120, 130])                                         # four of sector 0 stay
    assert (full.weights > 0).sum() == 15 and not full.weights[[0, 10, 20]].any()


def test_a_fall_of_the_market_only_sells_the_leverage(score):
    held = dict.fromkeys(range(15), 0.7 / 15)
    calm, storm = ask(score, held, index=(0.0, 0.9)), ask(score, held, index=(0.0, 0.9), vol=0.35, up=False)
    assert sum(calm.index) > 0.8 and sum(storm.index) == 0
    assert np.allclose(storm.weights[:15], 0.7 / 15) and np.allclose(calm.weights, storm.weights)


def test_a_winner_may_grow_but_not_without_limit(score):
    held = dict.fromkeys(range(1, 15), 0.04)
    limit = RULES.most * RULES.own / RULES.names
    assert ask(score, held | {0: 0.13}).weights[0] == pytest.approx(0.13)
    p = ask(score, held | {0: 0.20})
    assert p.weights[0] == pytest.approx(limit)
    assert hold.why_resized(0.20, limit, RULES) == "ist auf 20 % des Kontos gewachsen, mehr als 14 % sollen nicht in einer Aktie stecken"


def test_the_part_in_shares_is_restored_when_it_is_far_off(score):
    small, large = ask(score, dict.fromkeys(range(15), 0.035)), ask(score, dict.fromkeys(range(15), 0.055))
    assert small.weights.sum() == pytest.approx(0.7) and large.weights.sum() == pytest.approx(0.7)
    assert ask(score, dict.fromkeys(range(15), 0.044)).weights.sum() == pytest.approx(0.66)       # close enough
    assert "70 % des Kontos" in hold.why_resized(0.035, 0.047, RULES)


# ------------------------------------------------------------------ news ----

@pytest.fixture
def feats(monkeypatch):
    """Four days, 40 companies without any news. The worst tenth counts as bad as a whole."""
    monkeypatch.setattr(hold, "GLOOMY", 0.1)
    return {k: np.zeros((4, 40), np.float32) for k in hold.FEATURES}


def test_bad_news_are_recognised_on_the_day_they_come_out(feats):
    ok, mark, told = np.ones((4, 40), bool), np.tile(np.arange(40, dtype=np.float32), (4, 1)), np.zeros((4, 40), np.uint8)
    told[2, 10], told[3, 11] = DOWNGRADE, OUTLOOK
    feats["ear_fresh"][1:, 12], feats["ear_fresh"][1:, 13] = -0.15, -0.05
    out = hold.bad_news(told, feats, ok, mark)
    assert out[1:, 10].tolist() == [0, DOWNGRADE, 0] and out[3, 11] == OUTLOOK
    assert out[1:, 12].tolist() == [SLUMP, 0, 0] and not out[:, 13].any()
    assert (out[1:, :4] == GLOOM).all() and not (out[1:, 4:10] & GLOOM).any() and not out[0].any()       # the worst tenth of the day
    ok[2, 10] = ok[1, 12] = False                                                        # not ranked that day
    assert not hold.bad_news(told, feats, ok, mark)[[2, 1], [10, 12]].any()


def test_bad_news_of_one_day_do_not_depend_on_other_days(feats):
    rng = np.random.default_rng(5)
    for k in feats:
        feats[k] = rng.normal(0, 0.2, (4, 40)).round(1).astype(np.float32)
    ok, mark, told = rng.random((4, 40)) > 0.1, rng.normal(0, 1, (4, 40)).astype(np.float32), rng.integers(0, 4, (4, 40)).astype(np.uint8)
    whole = hold.bad_news(told, feats, ok, mark)
    assert (hold.bad_news(told, feats, ok, mark, 3)[3] == whole[3]).all()                # the daily run only asks for the last one
    early = hold.bad_news(told[:3], {k: v[:3] for k, v in feats.items()}, ok[:3], mark[:3])
    assert (early == whole[:3]).all() and whole.any()


def test_a_downgrade_only_counts_for_the_company_it_is_about(monkeypatch):
    """Real headlines: the archives tag them with competitors as well."""
    monkeypatch.setattr(headlines.names, "table", lambda: {"HD": "Home Depot", "LOW": "Lowes", "MCD": "Mcdonalds", "ELV": "Elevance Health"})
    title = ["Wedbush Downgrades Lowe's, Believes Best Days Of The Housing Cycle Are Behind Us"] * 2 + [
        "Goldman Sachs downgrades Anthem", "McDonald's Cuts Outlook After Downgrade", "Home Depot opens a store", "20 Downgrades: Home Depot, Lowe's ..."]
    n = pd.DataFrame({"t": [1, 1, 2, 3, 3, 3], "symbol": ["HD", "LOW", "ELV", "MCD", "HD", "HD"], "n_tags": [2, 2, 1, 5, 1, 20], "title": title})
    out = headlines.events(n.assign(flags=rule_bits(n["title"], n["symbol"])), ["ELV", "HD", "LOW", "MCD"], 5)
    assert out.tolist() == [[0] * 4, [0, 0, DOWNGRADE, 0], [DOWNGRADE, 0, 0, 0], [0, 0, 0, DOWNGRADE | OUTLOOK], [0] * 4]
    assert not headlines.events(n.assign(flags=0), ["HD"], 5).any()


def test_the_headline_that_fits_the_reason_is_quoted():
    titles = ["XYZ Downgraded to Sell at Big Bank", "XYZ opens a new office", "XYZ sinks after awful quarter", "XYZ Cuts Full-Year Outlook"]
    n = pd.DataFrame({"title": titles, "tone": [-0.3, 0.1, -0.9, np.nan], "flags": rule_bits(pd.Series(titles), pd.Series(["XYZ"] * 4)),
                      "known_at": pd.date_range("2026-01-05", periods=4, tz="UTC"), "n_tags": 2, "ago": 0})
    find = lambda n, code: headlines.behind(n, code, "XYZ", "Example Works")
    assert find(n, DOWNGRADE) == titles[0] and find(n, OUTLOOK | GLOOM) == titles[3]
    assert find(n, GLOOM) == find(n, SLUMP) == titles[2]
    assert find(n.iloc[1:2], GLOOM) == "" and find(n.iloc[:0], DOWNGRADE) == ""
    # a report on the whole market explains nothing, however sad it is
    other = n.assign(title=["Top Downgrades of the Day", *n["title"][1:].str.replace("XYZ", "Market")])
    assert find(other, GLOOM) == find(other, DOWNGRADE) == ""
    # if the company is the only one a downgrade is tagged with, it is meant, but a headline with its name comes first
    alone = other.assign(n_tags=1, known_at=other["known_at"] + pd.Timedelta(days=9))
    assert find(alone, DOWNGRADE) == "Top Downgrades of the Day" and find(pd.concat([n, alone]), DOWNGRADE) == titles[0]
    # old headlines: the downgrade is not today's, and what came before the results does not explain a slump after them
    old = n.assign(ago=headlines.FRESH)
    assert find(old, DOWNGRADE) == find(old, GLOOM) == titles[2] and find(old, SLUMP) == ""
    assert find(n.assign(title="XYZ " + "word " * 60), GLOOM).endswith("word …") and len(find(n.assign(title="XYZ " + "word " * 60), GLOOM)) < 160


@pytest.mark.parametrize("title, symbol, name, yes", [
    ("Yum! Shares Down 0.3%", "YUM", "Yum Brands", True), ("US Market Indexes Lower Friday", "AXP", "American Express", False),
    ("American Express falls", "AXP", "American Express", True), ("American Airlines falls", "AXP", "American Express", False),
    ("Biogen Cancels Out Of Conference", "JNJ", "Johnson & Johnson", False), ("AT&T cuts jobs", "T", "AT&T", True), ("Why T is down", "T", "AT&T", False),
    ("Large Inflows: IWO, MANH, NBIX", "MANH", "Manhattan Associates", True), ("Targeted ads disappoint", "TGT", "Target", False), ("Sad", "X", "", False),
    ("TripAdvisor Price Target Cut", "TGT", "Target", False), ("Target Misses", "TGT", "Target", True), ("McDonald\u2019s falls", "MCD", "Mcdonalds", True),
    ("Est\u00e9e Lauder Slashes Outlook", "EL", "Estee Lauder Companies", True), ("JC Penney falls", "JCP", "J.C. Penney", True),
    ("Bank of Montreal falls", "BAC", "Bank of America", False), ("S&P 500 falls", "SPGI", "S&P Global", False), ("Google falls", "GOOGL", "Alphabet", True)])
def test_a_headline_has_to_name_the_company(title, symbol, name, yes):
    assert headlines.about(title, symbol, name) == yes


def test_bad_news_in_words():
    v = pd.Series({"reaction": -0.142, "up": 1.0, "down": 3.0})
    assert reasons.bad_news(DOWNGRADE | SLUMP, v, "Titel") == "Schlechte Nachricht: Analysten stufen die Aktie ab, Kurs nach den Quartalszahlen -14,2 % gegenüber der Branche: „Titel“"
    assert reasons.bad_news(GLOOM, v) == "Schlechte Nachricht: Nachrichten insgesamt unter den schlechtesten 2 % aller Firmen (3 Senkungen durch Analysten in zwei Wochen)"
    assert reasons.bad_news(OUTLOOK | GLOOM, v * 0).endswith("Prognose gesenkt, Nachrichten insgesamt unter den schlechtesten 2 % aller Firmen")


# ------------------------------------------------- simulator and account ----

@pytest.fixture(scope="module")
def played(market, signal):
    score, ok, ivol = signal
    slow, push = score.copy(), np.random.default_rng(9).normal(0, 0.14, score.shape)
    for t in range(1, len(slow)):                            # ranks that change within months
        slow[t] = 0.99 * slow[t - 1] + push[t]
    news = np.where(np.random.default_rng(4).random(score.shape) < 0.01, DOWNGRADE, 0).astype(np.uint8)
    res = simulator.simulate(market, slow, ok, ivol, START, STOP, Costs(), RULES, rf=np.full(len(market.days), 0.03), news=news)
    return slow, news, res


def test_the_simulated_account_only_holds_paid_shares_and_rests_after_a_sale(played, market):
    slow, news, res = played
    d = res.daily
    assert (res.weights >= 0).all() and (d["short_size"] == 0).all() and d["long_size"].between(0.5, 0.85).all()
    assert (d["credit"] < 0.02).all()                                                    # only the costs of the day
    j, a, b = review.runs(res.weights)
    again = [a2 - b1 for j1, b1 in zip(j, b) for j2, a2 in zip(j, a) if j1 == j2 and a2 >= b1]
    assert len(j) > 20 and (not again or min(again) >= RULES.pause)
    assert np.median(b - a) > 20
    np.testing.assert_allclose(d["ret"], d[["long", "core"]].sum(axis=1) - d["cost"] - d["financing"], atol=1e-12)


def test_a_share_comes_back_only_after_half_a_year(market, signal):
    """Every ten days another share ranks last for one day. Without the rest it would be back when the next one goes."""
    _, ok, ivol = signal
    score = np.tile(-np.arange(300, dtype=np.float32), (len(market.days), 1))
    good = np.flatnonzero(ok[START:STOP].all(axis=0) & (market.adv[0] >= RULES.min_adv))[:40]
    for k, t in enumerate(range(START + 10, STOP, 10)):
        score[t, good[k]] = -1000
    play = lambda rules: review.runs(simulator.simulate(market, score, ok, ivol, START, STOP, Costs(), rules, rf=np.full(len(market.days), 0.03),
                                                        news=np.zeros(score.shape, np.uint8)).weights)
    gaps = lambda j, a, b: [a2 - b1 for j1, b1 in zip(j, b) for j2, a2 in zip(j, a) if j1 == j2 and a2 >= b1]
    assert min(gaps(*play(RULES))) >= RULES.pause and min(gaps(*play(replace(RULES, pause=0)))) < 20


def test_the_future_changes_nothing(played, market, signal):
    slow, news, res = played
    _, ok, ivol = signal
    cut = 420
    other, bad = slow.copy(), news.copy()
    other[cut:], bad[cut:] = -other[cut:], GLOOM
    again = simulator.simulate(market, other, ok, ivol, START, STOP, Costs(), RULES, rf=np.full(len(market.days), 0.03), news=bad)
    assert (again.weights[:cut - START] == res.weights[:cut - START]).all() and (again.weights[cut - START:] != res.weights[cut - START:]).any()
