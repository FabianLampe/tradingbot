"""The look back at the backtest: every position once, with the reasons of that morning."""
from collections import defaultdict
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.explain import headlines, reasons, review
from src.features import panel
from src.model.ranking import ANALYST, SELLERS, Ranking, speed
from src.portfolio import hold, savings, settings, simulator, strategies
from src.portfolio.builder import Costs, Rules

START, STOP = 300, 500


def look(m, signal) -> SimpleNamespace:
    """What the explanations read: prices, risk and the numbers behind every group."""
    _, ok, ivol = signal
    T, N = m.shape
    c = m.ac
    high = pd.DataFrame(c).rolling(252, min_periods=20).max().shift(1).to_numpy(np.float32)
    feats = defaultdict(lambda: np.full((T, N), np.nan, np.float32))
    feats["off_high"] = np.vstack([np.full((1, N), np.nan), c[:-1]]) / high - 1
    for k in ("n_upgrade", "n_target_up", "n_downgrade", "n_target_down", "ins_buy"):
        feats[k] = np.zeros((T, N), np.float32)
    graph = SimpleNamespace(block=lambda t: 0, w=np.ones((1, N, 2)), idx=np.zeros((1, N, 2), int))
    return SimpleNamespace(m=m, feats=feats, ok=ok, ivol=ivol, beta=np.ones((T, N), np.float32), graph=graph)


@pytest.fixture(scope="module")
def ranking(market) -> Ranking:
    g = np.random.default_rng(5)
    T, N = market.shape
    groups = [k for k in reasons.WHAT if k not in (SELLERS, ANALYST)]                    # the ranking most strategies follow
    taste, noise = g.normal(0, 0.5, (len(groups), N)), 0.15
    parts = {k: (taste[i] + g.normal(0, noise, (T, N))).astype(np.float32) for i, k in enumerate(groups)}
    std = lambda s: (lambda v: (v - v.mean(1, keepdims=True)) / v.std(1, keepdims=True))(sum(v for k, v in parts.items() if speed(k) == s))
    return Ranking(std("slow"), std("fast"), parts, pd.DataFrame())


def played(m, signal, r, rules=replace(Rules(), dial=1.0)):
    score = r.alpha(np.ones(m.shape, np.float32), review.HORIZON)
    res = simulator.simulate(m, score, signal[1], signal[2], START, STOP, Costs(), rules, rf=np.zeros(len(m.days)))
    x = look(m, signal)
    d = review.trades(x, r, score, res.weights[:len(res.daily)], res.daily["equity"].to_numpy(), START, rules)
    return d, res, score, x


def test_every_position_has_one_start_and_one_end():
    w = np.zeros((6, 3))
    w[1:3, 0], w[4:, 0], w[0:5, 1] = 0.1, 0.2, -0.1                  # bought twice, the second still open; one short
    j, a, b = review.runs(w)
    assert list(zip(j.tolist(), a.tolist(), b.tolist())) == [(0, 1, 3), (0, 4, 6), (1, 0, 5)]


def test_the_gains_of_all_positions_add_up_to_the_result(market, signal, ranking):
    d, res, _, _ = played(market, signal, ranking)
    before = np.r_[1.0, res.daily["equity"].to_numpy()[:-1]]
    for side, column in ((True, "long"), (False, "short")):
        assert d.loc[d["long"] == side, "gain"].sum() == pytest.approx((res.daily[column] * before).sum(), abs=1e-6)
    held = (res.weights[:len(res.daily)] != 0).sum(1)
    assert d["days"].sum() == held.sum() and d["closed"].isna().sum() == held[-1]
    first, bench = d[d["closed"].notna()].iloc[0], market.bench["ao"]
    assert first["index"] == pytest.approx(bench[first["closed"]] / bench[first["opened"]] - 1)
    # invented scores know nothing, so they are right about as often as guessing
    assert abs((d["right"] - d["guess"]).mean()) < 0.08 and d["guess"].between(0, 1).all()


def test_the_portfolio_adds_up_to_the_account(market, signal, ranking):
    """Trading only on Mondays: on the other days the next morning's positions must have exactly the value shown."""
    score, rules = ranking.alpha(np.ones(market.shape, np.float32), review.HORIZON), Rules()
    res = simulator.simulate(market, score, signal[1], signal[2], START, STOP, Costs(), rules, weekday=0, rf=np.zeros(len(market.days)))
    n, x, equity = len(res.daily), look(market, signal), res.daily["equity"].to_numpy()
    w = res.weights[:n]
    d = review.trades(x, ranking, score, w, equity, START, rules)
    quiet = [k for k in range(100, 115) if res.daily["traded"].iloc[k + 1] == 0][:5]
    p = review.portfolio(x, w, res.daily, START, rules, d, [*quiet, n - 1])
    np.testing.assert_allclose(p.groupby("date")["value"].sum(), equity[[*quiet, n - 1]])
    for k in quiet:
        now = p[(p["date"] == res.daily.index[k]) & p["symbol"].notna()].set_index("symbol")["value"]
        then = pd.Series(w[k + 1] * equity[k], market.ids)
        np.testing.assert_allclose(now.sort_index(), then[then != 0].sort_index(), rtol=1e-5)
    last, still = p[(p["date"] == res.daily.index[-1]) & p["symbol"].notna()].set_index("symbol"), d[d["closed"].isna()].set_index("symbol")
    assert set(last.index) == set(still.index) and (last["kind"] == "Kauf").eq(still["long"].reindex(last.index)).all()
    np.testing.assert_allclose(last["gain"], still["gain"].reindex(last.index), atol=1e-9)
    etf = p[p["kind"] == "ETF"].groupby("date")[["value", "acts_like"]].sum()
    assert (etf["acts_like"] >= etf["value"] - 1e-12).all() and etf["value"].max() > 0


def test_the_pieces_of_a_gain_fit_any_savings_plan(market, signal, ranking):
    d, res, _, _ = played(market, signal, ranking)
    n, equity, days = len(res.daily), res.daily["equity"].to_numpy(), res.daily.index
    p = review.pieces(market, res.weights[:n], equity, START, [77])
    whole = p.groupby(["symbol", "opened"])["gain"].sum()
    np.testing.assert_allclose(whole.reindex(pd.MultiIndex.from_frame(d[["symbol", "opened"]])), d["gain"], atol=1e-12)
    assert not p.duplicated(["symbol", "opened", "since"]).any() and len(p) > len(d)
    # money paid in every month: all pieces together must earn what the shares earned day by day
    value = savings.account(res.daily["ret"], savings.payments(days, 1000, 100))
    own = value / res.daily["equity"]
    earned = ((res.daily["long"] + res.daily["short"]) * own * res.daily["equity"] / (1 + res.daily["ret"])).sum()
    assert (p["gain"] * p["since"].map(own)).sum() == pytest.approx(earned, rel=1e-6)
    # and the pieces up to a cut are what the positions had earned by then
    then = p[p["since"] < days[77]].groupby(["symbol", "opened"])["gain"].sum()
    part = review.trades(look(market, signal), ranking, ranking.alpha(np.ones(market.shape, np.float32), review.HORIZON),
                         res.weights[:77], equity[:77], START, Rules()).set_index(["symbol", "opened"])["gain"]
    np.testing.assert_allclose(then.reindex(part.index), part, atol=1e-12)


def test_the_reasons_know_nothing_of_the_future(market, signal, ranking):
    d, _, _, _ = played(market, signal, ranking)
    cut = START + 120
    later = lambda v: np.vstack([v[:cut], v[cut:] * np.random.default_rng(1).uniform(0.5, 2.0, v[cut:].shape)]).astype(np.float32)
    e, _, _, _ = played(replace(market, ac=later(market.ac), px=later(market.px), ao=later(market.ao)), signal, ranking)
    day, cols = market.days[cut], ["symbol", "opened", "rank", "forecast", "main", "why"]
    known = lambda q: q[q["opened"] <= day][cols].sort_values(["opened", "symbol"]).reset_index(drop=True)
    assert len(known(d)) > 50
    pd.testing.assert_frame_equal(known(d), known(e))
    assert known(d)["why"].str.contains("in einem Jahr").any()


def test_the_main_reason_speaks_for_the_trade(market, signal, ranking):
    d, _, _, _ = played(market, signal, ranking)
    points = d[[c for c in d if c.startswith("g:")]].rename(columns=lambda c: c[2:])
    own = np.array([points.at[i, g] for i, g in d["main"].items()])
    assert (np.where(d["long"], own, -own) > 0).all()
    assert d.loc[d["long"], "rank"].max() <= 75 and (d["of"] - d["rank"])[~d["long"]].max() <= 75


@pytest.mark.parametrize("leave, reason", [(2.5, "better shares"), (0.3, "rank")])      # patient and impatient
def test_big_bets_say_how_big_and_why_they_end(market, signal, ranking, leave, reason):
    rules = replace(settings.load(strategies.RISK.config).rules, leave=leave)
    d, res, score, x = played(market, signal, ranking, rules)
    assert d["long"].all() and d["why"].str.match(r"\d+ % des Kontos: erwartet \+").all()
    assert (d["most"] >= d["weight"]).all() and d["most"].max() == pytest.approx(res.weights.max())
    early = d["why_closed"].str.contains("noch besser bewertete|zu klein geworden")
    assert d["closed"].notna().sum() > 3 and early.any() == (reason == "better shares")
    liquid = x.ok & (market.adv >= rules.min_adv)
    for r in d[d["closed"].notna()].itertuples():                       # the reason fits the rank among the shares it may buy
        t, j = market.days.get_loc(r.closed), market.ids.index(r.symbol)
        good = liquid[t, j] and (score[t, liquid[t]] > score[t, j]).sum() < rules.names * rules.leave
        assert good == early[r.Index]


GROUPS = list(reasons.WHAT)


def points(rank: float, **change: float) -> pd.Series:
    return pd.Series({"rank": rank, "of": 1500.0, **dict.fromkeys(GROUPS, 0.0), **change})


@pytest.mark.parametrize("long, now, fact, text", [
    (True, points(80), {"quoted": False}, "Übernahme"),
    (True, points(np.nan), {}, "gehört nicht mehr"),
    (True, points(20), {"adv": 1e6}, "zu wenig gehandelt"),
    (False, points(1490), {"vol": 0.06}, "schwankt zu stark"),
    (True, points(90, Trend=0.9, Nachrichten=-0.5), {}, "Rang von 5 auf 90 gefallen: Nachrichten schlechter als üblich"),
    (True, points(90, Trend=0.1), {}, "Rang von 5 auf 90 gefallen: Trend schwächer als beim Kauf"),
    (True, points(90, Trend=0.9), {}, "Rang von 5 auf 90 gefallen"),
])
def test_the_reason_for_leaving(long, now, fact, text):
    was = points(5 if long else 1495, Trend=0.9)
    fact = pd.Series({"quoted": True, "adv": 1e9, "vol": 0.01, "up": 0.0, "down": 0.0, "insiders": 0.0, **fact})
    said = review.why_closed(long, was, now, fact, [], Rules())
    assert text in said and (said == text or not text.startswith("Rang"))


def test_other_short_sellers_are_a_reason_to_leave():
    fact = pd.Series({"quoted": True, "adv": 1e9, "vol": 0.01, "sold_short": 0.1, "cover": 3.0})
    said = lambda long, a, b, x, y: review.why_closed(long, points(a, **{SELLERS: x}), points(b, **{SELLERS: y}), fact, [], Rules())
    assert said(True, 5, 90, 0.9, 0.1) == "Rang von 5 auf 90 gefallen: mehr Leerverkäufe durch andere als am Anfang"
    assert said(False, 1495, 1300, -0.9, -0.1) == "Rang von 1495 auf 1300 gestiegen: weniger Leerverkäufe durch andere als am Anfang"
    assert "viele wetten gegen die Firma" in said(True, 5, 90, 0.9, -0.5)


def test_the_check_shows_whether_forecasts_came_true(market, signal, ranking, monkeypatch):
    x = look(market, signal)
    came = panel.neutral(panel.forward_returns(market, review.HORIZON), x.beta, market.sector, x.ok)
    monkeypatch.setattr(review, "GROUPS", 5)
    seer = Ranking(np.nan_to_num(came), np.zeros(market.shape), {}, pd.DataFrame())
    good = review.forecast_check(x, seer, np.nan_to_num(came), START)
    assert set(good["group"]) == {1, 2, 3, 4, 5} and good.groupby("year")["real"].apply(lambda s: s.is_monotonic_increasing).all()
    d = review.forecast_check(x, ranking, ranking.alpha(np.ones(market.shape), 40), START).set_index(["year", "group"])
    assert d["forecast"].unstack()[5].gt(d["forecast"].unstack()[1]).all()
    assert abs(d["real"].unstack()[5] - d["real"].unstack()[1]).max() < 0.03          # invented numbers know nothing


def test_a_sale_on_bad_news_is_explained_with_the_day_of_the_sale(market, signal, ranking, monkeypatch):
    rules = hold.Rules(own=0.7, names=15, short_book=0.0, long_min=0.0, strict=0.0)
    news = np.where(np.random.default_rng(8).random(market.shape) < 0.03, hold.SLUMP, 0).astype(np.uint8)
    score = ranking.alpha(np.ones(market.shape, np.float32), review.HORIZON)
    res = simulator.simulate(market, score, signal[1], signal[2], START, STOP, Costs(), rules, rf=np.zeros(len(market.days)), news=news)
    x = look(market, signal)
    x.feats["earn_age"] = np.zeros(market.shape, np.float32)
    x.feats["ear"] = np.repeat(-np.arange(len(market.days), dtype=np.float32)[:, None] / 1000, market.shape[1], axis=1)      # another number every day
    monkeypatch.setattr(review.headlines, "of_the_past", lambda days, sales: [f"{s.symbol} {days[s.t].date()}" for s in sales.itertuples()])
    d = review.trades(x, ranking, score, res.weights[:len(res.daily)], res.daily["equity"].to_numpy(), START, rules, news)
    bad = d[d["bad_news"]]
    assert len(bad) > 5 and (d["bad_news"] <= d["closed"].notna()).all()
    for r in bad.itertuples():
        t = market.days.get_loc(r.closed)
        assert r.why_closed.startswith(f"Schlechte Nachricht: Kurs nach den Quartalszahlen {-t / 10:+.1f} %".replace(".", ","))
        assert f"„{r.symbol} {r.closed.date()}“. Mit Rang " in r.why_closed and news[t, market.ids.index(r.symbol)]
    assert not d.loc[~d["bad_news"], "why_closed"].str.contains("Schlechte Nachricht").any()


def test_headlines_after_the_sale_are_not_quoted(monkeypatch):
    days = pd.bdate_range("2026-01-05", periods=40)
    title = ["XYZ downgraded long ago", "XYZ downgraded", "XYZ downgraded too late", "ABC downgraded"]
    n = pd.DataFrame({"key": range(4), "symbol": ["XYZ", "XYZ", "XYZ", "ABC"], "known_at": days[[5, 20, 23, 21]].tz_localize("UTC"), "date_only": False,
                      "n_tags": 1, "flags": headlines.EVENT[hold.DOWNGRADE], "title": title})
    monkeypatch.setattr(headlines.news_archive, "load", lambda columns: n[columns])
    monkeypatch.setattr(headlines.calendar, "decision_day", lambda known, date_only, days: known.dt.tz_localize(None))
    monkeypatch.setattr(headlines, "tones", lambda news: np.full(len(news), -0.9))
    ask = lambda *t: headlines.of_the_past(days, pd.DataFrame({"symbol": "XYZ", "t": t, "code": hold.DOWNGRADE}))
    assert ask(20, 22, 23, 5, 15) == ["XYZ downgraded", "XYZ downgraded", "XYZ downgraded too late", "XYZ downgraded long ago", ""]
    told = headlines.events_of_the_past(days, ["ABC", "XYZ"])
    assert np.argwhere(told).tolist() == [[5, 1], [20, 1], [21, 0], [23, 1]]
    assert headlines.of_the_past(days, pd.DataFrame({"symbol": [], "t": [], "code": []})) == []
