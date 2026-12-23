"""The fifth strategy: another index, Bitcoin beside the gold, and short sales that cost a fee."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.data import bitcoin, calendar
from src.explain import losses, review
from src.portfolio import extras, gold, nasdaq, savings, settings, simulator, strategies
from src.portfolio.builder import Costs
from src.portfolio.nasdaq import Rules
from src.runtime import daily, paper
from test_paper import _replay

RULES = Rules(gold=0.06, coin=0.03, crowded=0.2, borrow=0.5)
START, STOP = 380, 460
FREE = Costs(fin_long=0, fin_short=0, etf_fee=0, lev_fee_2x=0, lev_fee_3x=0, index_bps=0, spread_mult=0)


@pytest.fixture(scope="module")
def legs(market) -> dict[str, pd.DataFrame]:
    """Gold that keeps rising and a wild Bitcoin that falls below its average for a while."""
    rng, T, out = np.random.default_rng(12), len(market.days), {}
    for sym, swing, fall in (("GLD", 0.006, 0.0), ("IBIT", 0.03, -0.05)):
        drift = np.where((np.arange(T) > 400) & (np.arange(T) < 425), fall, 6 * swing ** 2 + 0.001)
        close = 50 * np.cumprod(1 + drift + rng.normal(0, swing, T))
        out[sym] = pd.DataFrame({"ao": np.r_[50.0, close[:-1]] * (1 + rng.normal(0, swing / 3, T)), "ac": close, "adv": 1e9}, index=market.days)
    return out


@pytest.fixture(scope="module")
def shorted(market) -> np.ndarray:
    """Between nothing and half of all shares sold short; unknown for some companies."""
    v = np.broadcast_to(np.random.default_rng(13).uniform(0, 0.5, market.shape[1]), market.shape).astype(np.float32).copy()
    v[:, ::17] = np.nan
    v[430:, 1::2] *= 0.3                                       # half of them become less crowded on the way
    return v


def test_the_rules_are_those_of_the_gold_strategy_with_three_changes(tmp_path):
    c, plain = settings.load(strategies.NASDAQ.config), settings.load(strategies.GOLD.config)
    r = c.rules
    assert (r.index, r.sellers, r.crowded, r.borrow, r.coin, r.coin_most) == ("QQQ", 0.25, 0.2, 0.5, 0.03, 0.5) and c.start_capital == 1000
    assert replace(r, index="SPY", sellers=0.0, crowded=np.inf, borrow=0.0, coin=0.0) == plain.rules and c.costs == plain.costs
    for s in strategies.accounts():                            # nobody else has any of it
        if s.name != "Nasdaq-Bot":
            q = settings.load(s.config).rules
            assert (q.index, q.sellers, q.crowded, q.borrow, q.coin) == ("SPY", 0, np.inf, 0, 0) and s.ranking == "ranking.parquet"
    assert strategies.NASDAQ.ranking != "ranking.parquet"
    for wrong in ("index: dax", "bitcoin_risk: 0.5", "max_bitcoin: 2", "short_interest: 3", "borrow_fee: 5", "max_short_interest: 0"):
        bad = tmp_path / "x.yaml"
        bad.write_text(wrong, encoding="utf-8")
        with pytest.raises(ValueError, match=wrong.split(":")[0]):
            settings.load(bad)


def test_borrowing_a_share_costs_more_the_more_have_sold_it_short():
    fee = nasdaq.borrow_fee(np.array([0.0, 0.05, 0.10, 0.20, np.nan, 3.0], np.float32), RULES)
    assert fee == pytest.approx([0, 0, 0.025, 0.075, 0, 0.5])


def test_crowded_shares_are_never_sold_short(market, signal, shorted):
    score, ok, ivol = signal
    play = lambda **change: simulator.simulate(market, score, ok, ivol, START, STOP, Costs(), replace(RULES, gold=0.0, coin=0.0, **change),
                                               rf=np.full(len(market.days), 0.03), shorted=shorted)
    a, b = play(), play(crowded=np.inf)
    part = np.nan_to_num(shorted[START:START + len(a.daily)])
    held = lambda r: r.weights[:len(r.daily)]
    assert (held(b) < 0)[part > 0.2].any() and not (held(a) < 0)[part > 0.2].any() and (held(a) > 0)[part > 0.2].any()
    assert (a.daily["n_short"] >= 20).all()                    # others take their place
    # exactly the fee for what is held short overnight, on top of the usual costs
    fees, d = nasdaq.borrow_fee(shorted[START:START + len(b.daily)], RULES), b.daily
    nights = np.diff(market.days[START:START + len(d) + 1]).astype("timedelta64[D]").astype(int) / 365
    free = simulator.simulate(market, score, ok, ivol, START, STOP, Costs(), replace(RULES, gold=0.0, coin=0.0, crowded=np.inf, borrow=0.0),
                              rf=np.full(len(market.days), 0.03), shorted=shorted).daily
    first = -(np.minimum(held(b)[0], 0) @ fees[0]) * nights[0]
    assert first > 0 and d["financing"].iloc[0] - free["financing"].iloc[0] == pytest.approx(first)
    assert d["equity"].iloc[-1] < free["equity"].iloc[-1]


def test_bitcoin_costs_more_than_gold_and_ties_up_its_whole_value():
    au, coin = RULES.extras
    assert (au.symbol, coin.symbol, coin.key) == ("GLD", "IBIT", "bitcoin") and (au.reserve, coin.reserve) == pytest.approx((0.1, 1.0))
    q = {"IBIT": paper.Quote(50, 50, 50, 1e9), "A": paper.Quote(10, 10, 10, 1e9)}
    s = paper.State("2024-01-02", 1000.0, {"IBIT": 200.0, "A": 300.0})
    _, row, _ = paper.settle_day(s, "2024-01-03", [], q, paper.Quote(1, 1, 1), 0.02, 365, Costs(), RULES)
    assert row["financing"] == pytest.approx(200 * (0.02 + 0.03 + 0.05))
    # 1000 of shares and 200 for Bitcoin: 200 are missing, of which 60 % count as in every account
    s = paper.State("2024-01-02", 1000.0, {"IBIT": 200.0, "A": 1000.0})
    _, row, _ = paper.settle_day(s, "2024-01-03", [], q, paper.Quote(1, 1, 1), 0.02, 365, Costs(), RULES)
    assert row["financing"] == pytest.approx(200 * 0.10 + 200 / 0.6 * 0.05)
    # a trade costs 0.3 %, however much of it is traded in the world
    _, row, fills = paper.settle_day(paper.State(None, 1000.0), "2024-01-03", [{"symbol": "IBIT", "value": 200.0}], q, paper.Quote(1, 1, 1), 0.02, 0, Costs(), RULES)
    assert row["cost"] == pytest.approx(0.6) and fills[0]["status"] == "ausgeführt"


def test_the_paper_account_pays_the_fee_for_borrowing_and_is_compared_with_the_sp500():
    q = {"S": paper.Quote(10, 10, 10, 1e9)}
    s = paper.State("2024-01-02", 1000.0, {"S": -400.0, paper.CORE: 500.0}, 2.0)
    now, row, _ = paper.settle_day(s, "2024-01-03", [], q, paper.Quote(100, 100, 110), 0.0, 365, FREE, RULES, set(), paper.Quote(400, 400, 420), {"S": 0.05, "X": 0.4})
    assert row["financing"] == pytest.approx(400 * 0.05) and row["equity"] == pytest.approx(1000 + 50 - 20)
    assert now.benchmark == pytest.approx(2.0 * 1.05)          # not the 10 % of its own index


def test_the_paper_account_books_everything_like_the_simulator_to_the_cent(market, signal, legs, shorted):
    """No leveraged ETF and interest that cancels out, as in the tests of the other accounts. The fee for borrowing is
    counted from close to close here and from open to open there, so it may differ by a few cents."""
    costs = Costs(fin_long=-0.03, fin_short=0.03, etf_fee=0.0, lev_fee_2x=-0.03, lev_fee_3x=-0.06)
    rules = replace(RULES, dial=0.15, coin_rate=0.0)
    sim, own, state = _replay(market, signal, replace(rules, borrow=0.0), costs, 0.03, START, STOP, legs=legs, shorted=shorted)
    without, _, _ = _replay(market, signal, replace(rules, borrow=0.0, coin=0.0), costs, 0.03, START, STOP, legs=legs, shorted=shorted)
    assert np.abs(sim - own).max() < 0.01 and np.abs(sim - without).max() > 3
    sim2, own2, _ = _replay(market, signal, rules, costs, 0.03, START, STOP, legs=legs, shorted=shorted)
    assert np.abs(sim2 - own2).max() < 0.1 and (sim - sim2)[-1] > 1


def test_the_paper_account_books_everything_with_all_costs(market, signal, legs, shorted, tmp_path):
    db = tmp_path / "p.sqlite"
    sim, own, _ = _replay(market, signal, replace(RULES, dial=3.0, max_beta=3.0), Costs(), 0.035, START, STOP, db, legs, shorted)
    assert np.abs(own / sim - 1).max() < 0.012
    t = paper.table("trades", db).query("symbol == 'IBIT'")
    assert len(t) >= 1 and t["closed"].notna().any()           # sold while it was below its average


def test_every_leg_is_added_day_by_day(market, signal, legs, shorted):
    score, ok, ivol = signal
    d = simulator.simulate(market, score, ok, ivol, START, STOP, Costs(), RULES, rf=np.full(len(market.days), 0.03), legs=legs, shorted=shorted).daily
    for key, sym in (("gold", "GLD"), ("bitcoin", "IBIT")):
        move = legs[sym]["ao"].shift(-1) / legs[sym]["ao"] - 1
        np.testing.assert_allclose(d[key], d[f"{key}_size"] * move.reindex(d.index), atol=1e-12)
    np.testing.assert_allclose(d["ret"], d[["long", "short", "core", "gold", "bitcoin"]].sum(axis=1) - d["cost"] - d["financing"], atol=1e-12)
    np.testing.assert_allclose(losses.played(d).sum(axis=1), d["ret"], atol=1e-12)
    assert {"Gold", "Bitcoin"} <= set(losses.played(d)) and (d["bitcoin_size"] == 0).any() and 0 < d["bitcoin_size"].max() <= 0.51
    # interest: everything on credit pays the usual rate, Bitcoin 5 % more, and both tie up cash that has to be borrowed as well
    nights = np.diff(market.days[START:START + len(d) + 1]).astype("timedelta64[D]").astype(int) / 365
    need = d["x1"] + d["x2"] / 3 + d["long_size"] + RULES.reserve * d["short_size"] + 0.1 * d["gold_size"] + 1.0 * d["bitcoin_size"]
    np.testing.assert_allclose(d["credit"], np.maximum(need - 1, 0) / (1 - RULES.reserve) + d["gold_size"] + d["bitcoin_size"], atol=1e-12)
    cheap = simulator.simulate(market, score, ok, ivol, START, START + 5, Costs(), replace(RULES, coin_rate=0.0), rf=np.full(len(market.days), 0.03),
                               legs=legs, shorted=shorted).daily
    assert d["financing"].iloc[0] - cheap["financing"].iloc[0] == pytest.approx(0.05 * d["bitcoin_size"].iloc[0] * nights[0]) and d["bitcoin_size"].iloc[0] > 0
    paid = pd.Series(100.0, d.index)                           # who pays in later buys some of everything
    cost = lambda x: (paid - savings.invested(paid, x, 3.0)).iloc[1]
    assert cost(d) - cost(d.assign(bitcoin_size=0.0)) == pytest.approx(100 * d["bitcoin_size"].iloc[1] * d["cost"].sum() / d["traded"].sum())


def test_the_portfolio_adds_up_and_names_the_right_index(market, signal, legs, shorted):
    score, ok, ivol = signal
    rules = replace(RULES, index="QQQ", dial=3.0, max_beta=3.0)
    res = simulator.simulate(market, score, ok, ivol, START, STOP, Costs(), rules, rf=np.zeros(len(market.days)), legs=legs, shorted=shorted)
    n = len(res.daily)
    done = pd.DataFrame(columns=["symbol", "opened", "name", "sector", "long", "why"]).astype({"opened": market.days.dtype, "long": bool})
    none = int(np.flatnonzero(res.daily["bitcoin_size"] == 0)[0])
    p = review.portfolio(SimpleNamespace(m=market), res.weights[:n], res.daily, START, rules, done, [3, none, n - 1])
    np.testing.assert_allclose(p.groupby("date")["value"].sum(), res.daily["equity"].iloc[[3, none, n - 1]])
    side = p[~p["kind"].isin(["Kauf", "Leerverkauf"])].set_index("date")
    assert set(side.loc[[res.daily.index[3]], "name"]) == {"Nasdaq-100-ETF", "Nasdaq-100-ETF mit 3-fachem Hebel", "Gold", "Bitcoin", "Bargeld"}
    assert "Bitcoin" not in set(side.loc[[res.daily.index[none]], "kind"])


def test_a_short_sale_that_became_too_crowded_says_so():
    now = pd.Series({"rank": 1490.0, "of": 1500.0, "Trend": -1.0})
    fact = pd.Series({"quoted": True, "adv": 1e9, "vol": 0.02, "sold_short": 0.234})
    text = review.why_closed(False, now, now, fact, [], RULES)
    assert text == "schon 23 % der Aktien sind leerverkauft, das Leihen ist dann teuer oder gar nicht möglich (Rang 1490)"
    assert "leerverkauft" not in review.why_closed(False, now, now, fact, [], replace(RULES, crowded=np.inf))
    assert "leerverkauft" not in review.why_closed(True, now, now, fact, [], RULES)


def test_bitcoin_at_the_hours_of_the_exchange():
    """09:30 and 16:00 in New York are 14:30 and 21:00 UTC in winter, 13:30 and 20:00 in summer."""
    days = pd.DatetimeIndex(["2021-01-15", "2021-07-15"])
    hours = pd.date_range("2021-01-01", "2021-07-31", freq="30min", tz="UTC")
    d = bitcoin.at_the_exchange(pd.Series(np.arange(len(hours), dtype=float), hours), days)
    at = lambda s: hours.get_loc(pd.Timestamp(s, tz="UTC"))
    assert d.to_numpy().tolist() == [[at("2021-01-15 14:30"), at("2021-01-15 21:00")], [at("2021-07-15 13:30"), at("2021-07-15 20:00")]]


def test_bitcoin_and_its_etf_are_joined_without_a_jump(tmp_path, monkeypatch):
    days = calendar.trading_days("2024-01-08", "2024-01-17")
    past = pd.DataFrame({"ao": [44e3, 46e3, 45e3, 48e3], "ac": [45e3, 46e3, 47e3, 46e3]}, index=days[:4])
    past.to_parquet(tmp_path / "bitcoin.parquet")
    etf = pd.DataFrame({"open": [28.0, 26.0, 25.0], "close": [23.0, 25.0, 24.0], "adj_close": [23.0, 25.0, 24.0], "volume": 1e6}, index=days[3:6])
    monkeypatch.setattr(bitcoin, "FILE", tmp_path / "bitcoin.parquet")
    monkeypatch.setattr(extras.db, "read_prices", lambda s: etf)
    d = nasdaq.bitcoin(days)
    assert d["ac"].iloc[:6].tolist() == pytest.approx([22.5, 23.0, 23.5, 23.0, 25.0, 24.0]) and d["ao"].iloc[:4].tolist() == pytest.approx([22, 23, 22.5, 28])
    assert d.index.equals(days) and np.isnan(d["ac"].iloc[6])
    monkeypatch.setattr(bitcoin, "FILE", tmp_path / "nothing.parquet")               # the live bot does not need the past
    assert nasdaq.bitcoin(days)["ac"].iloc[3:6].tolist() == [23.0, 25.0, 24.0] and nasdaq.bitcoin(days)["ac"].iloc[:3].isna().all()


@pytest.fixture
def qqq(market, monkeypatch):
    """An index that moves twice as much as the other one, with a dividend."""
    r = market.bench["ac"].pct_change().fillna(0.0) * 2
    c = 200 * (1 + r).cumprod()
    f = pd.DataFrame({"open": c.shift(1, fill_value=200.0) * (1 + r / 3), "close": c, "adj_close": c * np.linspace(0.9, 1, len(c)), "volume": 1e8})
    monkeypatch.setattr(nasdaq.db, "read_prices", lambda s: {"QQQ": f}[s])
    return f


def test_the_index_part_follows_another_index(market, signal, qqq):
    score, ok, ivol = signal
    m = nasdaq.follow(market, "QQQ")
    assert nasdaq.follow(market, "SPY") is market and market.bench["ac"].iloc[0] != m.bench["ac"].iloc[0]
    assert m.bench["ac"].iloc[5] == pytest.approx(qqq["adj_close"].iloc[5]) and m.bench["ao"].iloc[5] == pytest.approx(qqq["open"].iloc[5] * qqq["adj_close"].iloc[5] / qqq["close"].iloc[5])
    play = lambda x: simulator.simulate(x, score, ok, ivol, START, STOP, Costs(), Rules(dial=3.0, max_beta=3.0), rf=np.zeros(len(m.days))).daily
    a, b = play(market), play(m)
    np.testing.assert_allclose(b["core"], (b["x1"] + b["x2"]) * (m.bench["ao"].shift(-1) / m.bench["ao"] - 1).reindex(b.index), atol=1e-12)
    assert (b["x1"] + b["x2"]).mean() < 0.8 * (a["x1"] + a["x2"]).mean()                    # it swings more, so less of it is bought


@pytest.fixture
def today(market, signal, legs, shorted, qqq, monkeypatch, tmp_path):
    """The live bot on row 370 of the invented market; returns a function that plans for a strategy."""
    score, ok, ivol = signal
    t, crowd = 370, shorted[:371].copy()
    m = replace(market, days=market.days[:t + 1], bench=market.bench.iloc[:t + 1])
    worst = np.argsort(np.where(ok[t], score[t], 9))[:3]
    crowd[:, worst] = [0.35, 0.18, 0.02]
    x = SimpleNamespace(m=m, ok=ok[:t + 1], ivol=ivol, news=pd.DataFrame({"t": [t]}), feats={"short_part": crowd})
    r = SimpleNamespace(slow=score, alpha=lambda vol, h: score, parts={})
    ranked = pd.DataFrame({"symbol": m.ids, "rank": np.arange(1, 301), "pro": "gut", "contra": "schlecht", "f:sold_short": crowd[t]})
    known = {s: p[p.index < m.days[t]].reindex(market.days) for s, p in legs.items()}
    monkeypatch.setattr(extras, "prices", lambda sym, days: known[sym].reindex(days))
    monkeypatch.setattr(bitcoin, "FILE", tmp_path / "nothing.parquet")
    monkeypatch.setattr(daily, "eur_usd", lambda: 1.0)
    monkeypatch.setattr(daily, "history", lambda sym: pd.DataFrame({"px": [{"SPY": 500.0, "QQQ": 400.0}[sym]]}) if sym in ("SPY", "QQQ") else None)
    plan = lambda s: daily._orders(s, x, r, t, ranked, pd.DataFrame({"symbol": []}), m.days[t], lambda text: None)
    return plan, [m.ids[j] for j in worst], m, t


def test_the_live_bot_trades_the_new_strategy(today, monkeypatch):
    plan, (crowded, dear, cheap), m, t = today
    s = strategies.NASDAQ
    p = plan(s)
    o = paper.open_orders(s.account).set_index("symbol")
    assert crowded not in o.index and o.at[dear, "action"] == "Leerverkaufen" and o.at[cheap, "action"] == "Leerverkaufen"
    assert p["borrow"][dear] == pytest.approx(0.065, abs=1e-4) and p["borrow"][cheap] == 0 and crowded not in p["borrow"]
    assert o.at[dear, "reason"].endswith("Leihgebühr etwa 6 % im Jahr") and "Leihgebühr" not in o.at[cheap, "reason"]
    index = o.loc[[x for x in (paper.CORE, paper.LEVERED) if x in o.index]]
    assert len(index) and index["reason"].str.endswith("-Fache des Nasdaq-100").all()
    assert (index["ref_price"].dropna() == 400).all()
    assert o.at["IBIT", "value"] == pytest.approx(1000 * p["market"]["bitcoin"]) and o.at["IBIT", "reason"].startswith("Bitcoin liegt") and "GLD" in o.index
    # sold short long ago, now too crowded: bought back, and the reason says why
    held = {crowded: -50.0} | {k: v for k, v in o["value"].items()}
    monkeypatch.setattr(paper, "load_state", lambda path, start=1000.0: paper.State(str(m.days[t - 1].date()), 1000.0, held))
    plan(s)
    back = paper.open_orders(s.account).set_index("symbol")
    assert back.at[crowded, "action"] == "Zurückkaufen" and back.at[crowded, "reason"].startswith("schon 35 % der Aktien sind leerverkauft")


def test_the_reference_price_is_the_one_of_its_own_index(today, monkeypatch):
    plan, *_ = today
    calm = {s: replace(settings.load(s.config), rules=replace(settings.load(s.config).rules, dial=0.8)) for s in (strategies.NASDAQ, strategies.BOT)}
    for s, price in ((strategies.NASDAQ, 400), (strategies.BOT, 500)):
        monkeypatch.setattr(settings, "load", lambda path, c=calm[s]: c)
        plan(s)
        o = paper.open_orders(s.account).set_index("symbol").loc[paper.CORE]
        assert o["ref_price"] == price and o["shares"] == pytest.approx(o["value"] / price)


def test_the_others_are_not_touched_by_any_of_it(today):
    plan, (crowded, *_), _, _ = today
    p = plan(strategies.BOT)
    o = paper.open_orders(strategies.BOT.account).set_index("symbol")
    assert o.at[crowded, "action"] == "Leerverkaufen" and p["borrow"] == {} and not {"IBIT", "GLD"} & set(o.index)
    index = o.loc[[x for x in (paper.CORE, paper.LEVERED) if x in o.index]]
    assert index["reason"].str.endswith("-Fache des S&P 500").all() and "bitcoin" not in p["market"]


def test_without_a_price_of_its_index_only_this_strategy_stops(today, qqq):
    plan, _, m, t = today
    qqq.loc[m.days[t - 1]] = np.nan
    with pytest.raises(RuntimeError, match="QQQ-Kurs"):
        plan(strategies.NASDAQ)
    assert plan(strategies.BOT)["orders"] > 0


def test_the_evening_books_its_own_index_the_fee_and_the_sp500(monkeypatch, tmp_path):
    days = pd.DatetimeIndex(["2026-03-02", "2026-03-03", "2026-03-04"])
    frame = lambda o, c: pd.DataFrame({"open": o, "high": c, "low": o, "close": c, "adj_close": c, "volume": 1e8}, index=days, dtype=float)
    files = {"SPY": frame([500, 500, 500], [500, 500, 550]), "QQQ": frame([400, 400, 400], [400, 400, 480]), "S": frame([10, 10, 10], [10, 10, 10])}
    monkeypatch.setattr(daily.db, "read_prices", lambda x: files[x])
    monkeypatch.setattr(daily, "rate", lambda day: 0.0)
    monkeypatch.setattr(daily, "LIVE", tmp_path)
    monkeypatch.setattr(calendar, "last_session", lambda now=None: days[-1])
    rules = settings.load(strategies.NASDAQ.config).rules
    monkeypatch.setattr(settings, "load", lambda path: settings.Settings(rules, FREE, None, 1000.0))
    s = strategies.NASDAQ
    (tmp_path / s.plan).write_text('{"borrow": {"S": 0.365}}')
    order = lambda sym, value: {"symbol": sym, "action": "Kaufen", "value": value, "ref_day": "2026-03-02", "ref_price": 1.0}
    paper.place_orders("2026-03-03", [order(paper.CORE, 500.0), order("S", -300.0)], "vorher", s.account)
    assert daily.settle(s, lambda text: None) == 2
    a = paper.table("account", s.account)
    assert a["equity"].tolist() == pytest.approx([1000, 1000 + 100 - 300 * 0.001]) and a["benchmark"].iloc[-1] == pytest.approx(1.1)
    files["QQQ"].loc[days[-1]] = np.nan
    daily._read.cache_clear()
    paper.place_orders("2026-03-03", [order(paper.CORE, 500.0)], "vorher", strategies.BOT.account)
    with pytest.raises(RuntimeError, match="QQQ-Kurs vom 2026-03-04"):
        daily.settle(strategies.BOT, lambda text: None)


def test_the_names_on_the_screen_follow_the_index():
    assert daily.labels(strategies.NASDAQ) == {paper.CORE: "Nasdaq-100-ETF", paper.LEVERED: "Nasdaq-100-ETF mit Hebel", "GLD": gold.NAME, "IBIT": "Bitcoin"}
    assert daily.labels(strategies.BOT)[paper.CORE] == "S&P-500-ETF"
