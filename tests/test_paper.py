import numpy as np
import pytest

from src.portfolio import simulator
from src.portfolio.builder import Costs, Rules
from src.runtime import paper


def _replay(market, signal, rules, costs, rate, start, stop, db=None):
    """Let the paper account trade the simulator's plans; returns both equity curves."""
    score, ok, ivol = signal
    rf = np.full(len(market.days), rate)
    plans = {}
    res = simulator.simulate(market, score, ok, ivol, start, stop, costs, rules, weekday=None, rf=rf,
                             on_plan=lambda t, p: plans.__setitem__(t, p))
    state = paper.State(None, 1000.0)
    ao, ac = market.ao.astype(float), market.ac.astype(float)
    b = market.bench
    at_open = []
    for t in range(start, stop):
        p = plans[t]
        want = {market.ids[j]: p.weights[j] * state.equity for j in np.flatnonzero(p.weights)}
        want[paper.CORE] = p.index[0] * state.equity
        want[paper.LEVERED] = p.index[1] / rules.lever * state.equity
        orders = [{"symbol": s, "value": want.get(s, 0.0) - state.positions.get(s, 0.0), "id": i}
                  for i, s in enumerate(sorted(set(want) | set(state.positions)))]
        orders = [o for o in orders if abs(o["value"]) > 1e-9]
        quotes = {s: paper.Quote(ac[t - 1, j], ao[t, j], ac[t, j], float(market.adv[t, j]))
                  for j, s in enumerate(market.ids)}
        gone = {s for j, s in enumerate(market.ids) if not np.isfinite(ac[t, j])}
        nights = (market.days[t] - market.days[t - 1]).days if state.day else 0
        index = paper.Quote(b["ac"].iloc[t - 1], b["ao"].iloc[t], b["ac"].iloc[t])
        state, row, _ = paper.settle_day(state, str(market.days[t].date()), orders, quotes, index,
                                         rate, nights, costs, rules, gone)
        if db is not None:
            paper.book(state, row, [], db)
        at_open.append(row["at_open"])
    assert rules.dial > 0.5 or not any(p.index[1] for p in plans.values())     # the exact test needs no leverage
    # the simulator's equity of day t is measured at the opening of day t+1
    return 1000 * res.daily["equity"].to_numpy()[:-1], np.array(at_open[1:]), state


def test_paper_account_books_like_the_simulator_to_the_cent(market, signal):
    """Same plans, same prices, 80 days with trades, gaps and a company that disappears.
    Without the leveraged ETF and with interest that cancels out, both must agree exactly."""
    rules = Rules(dial=0.15)
    costs = Costs(fin_long=-0.03, fin_short=0.03, etf_fee=0.0, lev_fee_2x=-0.03, lev_fee_3x=-0.06)
    sim, own, state = _replay(market, signal, rules, costs, 0.03, 380, 460)
    assert sum(v < 0 for v in state.positions.values()) == rules.names
    assert np.abs(sim - own).max() < 0.01


def test_paper_account_with_all_costs_and_leverage(market, signal, tmp_path):
    """The leveraged ETF resets at the close, the simulator at the open: tiny difference allowed."""
    db = tmp_path / "paper.sqlite"
    sim, own, state = _replay(market, signal, Rules(), Costs(), 0.035, 380, 460, db)
    assert np.abs(own / sim - 1).max() < 0.01
    log, trades = paper.table("account", db), paper.table("trades", db)
    assert len(log) == 80 and log["equity"].iloc[-1] == pytest.approx(state.equity)
    # every euro of the result is found again in the single trades, except the overnight interest
    assert trades["pnl"].sum() == pytest.approx(state.equity - 1000 + log["financing"].sum() + log["cost"].sum(),
                                                abs=0.05)


def test_long_and_short_earn_in_opposite_directions():
    q = {"A": paper.Quote(100, 100, 110, 1e9), "B": paper.Quote(100, 100, 90, 1e9)}
    flat = paper.Quote(400, 400, 400)
    free = Costs(fin_short=0, fin_long=0, etf_fee=0, index_bps=0, spread_mult=0)
    orders = [{"symbol": "A", "value": 300.0}, {"symbol": "B", "value": -200.0}]
    s, row, fills = paper.settle_day(paper.State(None, 1000.0), "2024-01-02", orders, q, flat, 0.0, 0, free, Rules())
    assert s.positions["A"] == pytest.approx(330) and s.positions["B"] == pytest.approx(-180)
    assert s.equity == pytest.approx(1050) and row["pnl_long"] == pytest.approx(30)
    assert row["pnl_short"] == pytest.approx(20) and all(f["status"] == "ausgeführt" for f in fills)


def test_order_without_a_quote_is_not_filled():
    q = {"A": paper.Quote(100, float("nan"), float("nan"))}
    s, row, fills = paper.settle_day(paper.State(None, 1000.0), "2024-01-02", [{"symbol": "A", "value": 300.0}], q,
                                     paper.Quote(400, 400, 400), 0.0, 0, Costs(), Rules())
    assert fills[0]["status"] == "nicht ausgeführt" and s.positions == {} and s.equity == 1000


def test_leveraged_etf_moves_three_times_as_much():
    up = paper.Quote(400, 400, 404)
    s, _, _ = paper.settle_day(paper.State(None, 1000.0), "2024-01-02", [{"symbol": paper.LEVERED, "value": 500.0}],
                               {}, up, 0.0, 0, Costs(index_bps=0), Rules(lever=3.0))
    assert s.positions[paper.LEVERED] == pytest.approx(515)


def test_orders_and_trades_survive_a_restart(tmp_path):
    db = tmp_path / "p.sqlite"
    paper.place_orders("2024-01-02", [{"symbol": "A", "action": "Kaufen", "value": 100.0}], "jetzt", db)
    paper.place_orders("2024-01-02", [{"symbol": "B", "action": "Kaufen", "value": 50.0}], "jetzt", db)
    o = paper.open_orders(db)
    assert o["symbol"].tolist() == ["B"]                      # a new decision replaces the old one
    q = {"B": paper.Quote(10, 10, 11, 1e9)}
    st, row, fills = paper.settle_day(paper.load_state(db), "2024-01-02", o.to_dict("records"), q,
                                      paper.Quote(1, 1, 1), 0.0, 0, Costs(), Rules())
    paper.book(st, row, fills, db)
    assert paper.open_orders(db).empty and paper.load_state(db).positions["B"] == pytest.approx(55)
    assert paper.table("trades", db)["pnl"].iloc[0] == pytest.approx(5 - 50 * 4e-4, abs=1e-6)
