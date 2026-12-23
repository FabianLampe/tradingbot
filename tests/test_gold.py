"""Gold as a second leg: only while it trends up, sized by its swings, paid completely on credit."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.explain import review
from src.portfolio import extras, nasdaq, savings, settings, simulator, strategies
from src.portfolio.builder import Costs
from src.portfolio.gold import Rules
from src.runtime import daily, paper
from test_paper import _replay

RULES = Rules(gold=0.06)
wanted = lambda close, rules: extras.wanted(close, rules.extras[0])
START, STOP = 380, 460


@pytest.fixture(scope="module")
def metal(market) -> pd.DataFrame:
    """Gold that rises for two years, falls below its average in the days that are played, and recovers."""
    rng = np.random.default_rng(11)
    T = len(market.days)
    drift = np.where((np.arange(T) > 385) & (np.arange(T) < 425), -0.012, 0.0015)
    close = 150 * np.cumprod(1 + drift + rng.normal(0, 0.006, T))
    open_ = np.r_[150.0, close[:-1]] * (1 + rng.normal(0, 0.002, T))
    return pd.DataFrame({"ao": open_, "ac": close, "adv": 1e9}, index=market.days)


def test_gold_is_held_only_above_its_average_and_less_of_it_when_it_swings(metal):
    part, c = wanted(metal["ac"], RULES), metal["ac"]
    below = (c < c.rolling(200).mean()).shift(1, fill_value=False)
    assert (part[below] == 0).all() and (part[~below].iloc[201:] > 0).all() and below.iloc[START:STOP].sum() > 5
    assert (wanted(c, replace(RULES, gold_trend=False)).iloc[201:] > 0).all()
    # 6 % swing for the account: gold with 6 % a year would fill it once, gold with 12 % half of it
    r = np.random.default_rng(1).normal(0.001, 0.12 / np.sqrt(252), 4000)
    wild = pd.Series(100 * np.cumprod(1 + r))
    assert wanted(wild, replace(RULES, gold_trend=False)).iloc[300:].mean() == pytest.approx(0.5, rel=0.05)
    assert wanted(100 * (wild / 100) ** 0.1, RULES).max() == RULES.gold_most


def test_the_part_in_gold_knows_nothing_of_the_same_day(metal):
    c, cut = metal["ac"], 400
    other = c.where(np.arange(len(c)) < cut, 0.5 * c)
    a, b = wanted(c, RULES), wanted(other, RULES)
    pd.testing.assert_series_equal(a.iloc[:cut + 1], b.iloc[:cut + 1])
    assert b.iloc[cut + 1] == 0 < a.iloc[cut - 20]
    late = c.copy()                                          # the last price comes too late: the one before counts
    late.iloc[-1] = np.nan
    assert np.isfinite(wanted(late, RULES)).all()


@pytest.mark.parametrize("now, want, new", [(0, 0.4, 0.4), (0.4, 0, 0), (0.4, 0.45, 0.4), (0.4, 0.55, 0.55), (0.4, 0.2, 0.2), (0, 0, 0)])
def test_small_changes_cause_no_trades(now, want, new):
    assert extras.resize(now, want, RULES.extras[0]) == new


def test_gold_costs_interest_on_all_of_it_even_with_cash_in_the_account():
    q = {"GLD": paper.Quote(100, 100, 100, 1e9), "A": paper.Quote(10, 10, 10, 1e9)}
    s = paper.State("2024-01-02", 1000.0, {"GLD": 400.0, "A": 300.0})
    _, row, _ = paper.settle_day(s, "2024-01-03", [], q, paper.Quote(1, 1, 1), 0.02, 365, Costs(), RULES)
    assert row["financing"] == pytest.approx(400 * 0.05)
    # without cash its margin (5 %, kept twice) has to be borrowed as well: 1000 + 0.1 * 400 - 1000 = 40, of which 60 % count
    s = paper.State("2024-01-02", 1000.0, {"GLD": 400.0, "A": 1000.0})
    _, row, _ = paper.settle_day(s, "2024-01-03", [], q, paper.Quote(1, 1, 1), 0.02, 365, Costs(), RULES)
    assert row["financing"] == pytest.approx((400 + 40 / 0.6) * 0.05)


def test_the_paper_account_books_gold_like_the_simulator_to_the_cent(market, signal, metal):
    """As without gold: no leveraged ETF and interest that cancels out, then both must agree exactly."""
    costs = Costs(fin_long=-0.03, fin_short=0.03, etf_fee=0.0, lev_fee_2x=-0.03, lev_fee_3x=-0.06)
    sim, own, state = _replay(market, signal, replace(RULES, dial=0.15), costs, 0.03, START, STOP, legs={"GLD": metal})
    without, _, _ = _replay(market, signal, replace(RULES, dial=0.15, gold=0.0), costs, 0.03, START, STOP)
    assert np.abs(sim - own).max() < 0.01 and np.abs(sim - without).max() > 5


def test_the_paper_account_books_gold_with_all_costs(market, signal, metal, tmp_path):
    db = tmp_path / "p.sqlite"
    sim, own, _ = _replay(market, signal, replace(RULES, dial=3.0, max_beta=3.0), Costs(), 0.035, START, STOP, db, {"GLD": metal})
    assert np.abs(own / sim - 1).max() < 0.01
    t = paper.table("trades", db).query("symbol == 'GLD'")
    assert len(t) >= 1 and t["closed"].notna().any() and (t["side"] == "kauf").all()


def test_gold_leaves_the_shares_and_the_index_alone(market, signal, metal):
    """Everything else is bought as without gold, and its result is added day by day."""
    score, ok, ivol = signal
    play = lambda part: simulator.simulate(market, score, ok, ivol, START, STOP, Costs(), replace(RULES, gold=part),
                                           rf=np.full(len(market.days), 0.03), legs={"GLD": metal})
    a, b = play(0.06), play(0.0)
    d = a.daily
    assert "gold" not in b.daily and (d["gold_size"] == 0).any() and d["gold_size"].max() > 0.3
    move = metal["ao"].shift(-1) / metal["ao"] - 1
    np.testing.assert_allclose(d["gold"], d["gold_size"] * move.reindex(d.index), atol=1e-12)
    np.testing.assert_allclose(d["ret"], d[["long", "short", "core", "gold"]].sum(axis=1) - d["cost"] - d["financing"], atol=1e-12)
    np.testing.assert_allclose(a.weights[0], b.weights[0])
    assert (d["credit"] >= d["gold_size"] - 1e-12).all() and (d["financing"] - b.daily["financing"]).iloc[5] > 0


def test_the_portfolio_with_gold_adds_up_to_the_account(market, signal, metal):
    score, ok, ivol = signal
    res = simulator.simulate(market, score, ok, ivol, START, STOP, Costs(), RULES, rf=np.zeros(len(market.days)), legs={"GLD": metal})
    n, x = len(res.daily), SimpleNamespace(m=market)
    done = pd.DataFrame(columns=["symbol", "opened", "name", "sector", "long", "why"]).astype({"opened": market.days.dtype, "long": bool})
    ends = [3, int(np.flatnonzero(res.daily["gold_size"] == 0)[0]), n - 1]
    p = review.portfolio(x, res.weights[:n], res.daily, START, RULES, done, ends)
    np.testing.assert_allclose(p.groupby("date")["value"].sum(), res.daily["equity"].iloc[ends])
    au = p[p["kind"] == "Gold"].set_index("date")["value"]
    assert res.daily.index[ends[1]] not in au.index                                  # nothing to show without gold
    first = res.daily.iloc[3]
    assert au.iloc[0] == pytest.approx(first["gold_size"] * (first["equity"] / (1 + first["ret"])) * metal["ao"].iloc[START + 4] / metal["ao"].iloc[START + 3])


def test_paying_in_also_buys_gold():
    days = pd.bdate_range("2015-01-02", "2015-03-31")
    d = pd.DataFrame({"long_size": 0.3, "short_size": 0.0, "x1": 0.0, "x2": 0.0, "cost": 0.0001, "traded": 0.1}, days)
    paid = savings.payments(days, 0, 100)
    lost = [(paid - savings.invested(paid, x, 3.0)).sum() for x in (d, d.assign(gold_size=0.3))]
    assert lost[1] == pytest.approx(2 * lost[0])


def test_only_one_strategy_holds_gold(tmp_path):
    c = settings.load(strategies.GOLD.config)
    assert c.rules.dial == c.rules.max_beta == 3.0 and c.rules.gold == 0.06 and c.start_capital == 1000
    bot = settings.load(strategies.BOT.config).rules
    assert replace(c.rules, dial=bot.dial, max_beta=bot.max_beta, gold=0.0) == bot      # everything else is the normal bot
    assert settings.load(strategies.RISK.config).rules.gold == 0
    for wrong in ("gold_risk: 0.5", "max_gold: 3", "max_market_risk: 4", "risk_level: 3.5"):
        bad = tmp_path / "x.yaml"
        bad.write_text(wrong, encoding="utf-8")
        with pytest.raises(ValueError, match=wrong.split(":")[0]):
            settings.load(bad)


def test_the_live_bot_orders_gold_and_says_why(market, signal, metal, monkeypatch):
    score, ok, ivol = signal
    s, t = strategies.GOLD, 370
    m = replace(market, days=market.days[:t + 1])
    x = SimpleNamespace(m=m, ok=ok, ivol=ivol, news=pd.DataFrame({"t": [t]}))
    x.m.bench = market.bench.iloc[:t + 1]
    r = SimpleNamespace(slow=score, alpha=lambda vol, h: score)
    ranked = pd.DataFrame({"symbol": m.ids, "rank": np.arange(1, 301), "pro": "gut", "contra": "schlecht"})
    known = metal[metal.index < m.days[t]].reindex(market.days)                       # today's prices do not exist yet
    monkeypatch.setattr(extras, "prices", lambda sym, days: {"GLD": known}[sym].reindex(days))
    monkeypatch.setattr(daily, "eur_usd", lambda: 1.0)
    monkeypatch.setattr(daily, "history", lambda sym: None)
    plan = lambda who: daily._orders(who, x, r, t, ranked, pd.DataFrame({"symbol": []}), m.days[t], lambda text: None)
    info = plan(s)["market"]
    o = paper.open_orders(s.account).set_index("symbol")
    assert o.at["GLD", "action"] == "Kaufen" and o.at["GLD", "value"] == pytest.approx(1000 * info["gold"]) and 0.2 < info["gold"] < 1.5
    assert o.at["GLD", "reason"].startswith("Gold liegt") and "auf Kredit" in o.at["GLD", "reason"]
    # once it is held, the same day asks for nothing more
    held = {sym: v for sym, v in o["value"].items()}
    monkeypatch.setattr(paper, "load_state", lambda path, start=1000.0: paper.State(str(m.days[t - 1].date()), 1000.0, held))
    plan(s)
    assert "GLD" not in set(paper.open_orders(s.account)["symbol"])
    # gold has fallen below its average: everything is sold, and the reason says so
    fallen = known.mul(np.where(np.arange(len(known)) == t - 1, 0.5, 1.0), axis=0)
    monkeypatch.setattr(extras, "prices", lambda sym, days: {"GLD": fallen}[sym].reindex(days))
    plan(s)
    sold = paper.open_orders(s.account).set_index("symbol").loc["GLD"]
    assert sold["action"] == "Verkaufen" and "unter seinen 200-Tage-Durchschnitt gefallen" in sold["reason"]
    # the other strategies never touch it
    monkeypatch.setattr(paper, "load_state", lambda path, start=1000.0: paper.State(None, 1000.0))
    assert "gold" not in plan(strategies.BOT)["market"] and "GLD" not in set(paper.open_orders(strategies.BOT.account)["symbol"])


def test_a_change_of_size_is_explained(metal):
    text = extras.why(metal["ac"], 0.3, 0.45, RULES.extras[0])
    assert text.startswith("Gold schwankt ruhiger als zuvor: jetzt 45 % des Kontos") and "6 % Schwankung" in text
    assert "stärker" in extras.why(metal["ac"], 0.45, 0.3, RULES.extras[0])
