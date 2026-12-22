"""Where the money goes: all parts together must always be the whole result."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.explain import losses
from src.portfolio import simulator, strategies
from src.portfolio.builder import Costs
from src.portfolio.gold import Rules
from src.runtime import notify, paper


@pytest.fixture(scope="module")
def parts(market, signal) -> pd.DataFrame:
    score, ok, ivol = signal
    return losses.played(simulator.simulate(market, score, ok, ivol, 260, 740, Costs(), Rules(), rf=np.full(len(market.days), 0.02)).daily)


def growth(parts: pd.DataFrame) -> pd.Series:
    return (1 + parts.sum(axis=1)).cumprod()


def test_the_parts_of_a_day_are_its_return(market, signal):
    score, ok, ivol = signal
    d = simulator.simulate(market, score, ok, ivol, 260, 300, Costs(), Rules(), rf=np.zeros(len(market.days))).daily
    p = losses.played(d)
    np.testing.assert_allclose(p.sum(axis=1), d["ret"], atol=1e-12)
    assert losses.METAL not in p and losses.SHORT in p                                 # only what the account really had
    assert losses.SHORT not in losses.played(d.assign(short=0.0)) and losses.METAL in losses.played(d.assign(gold=0.01))


def test_a_slump_goes_from_a_high_to_the_low_before_the_next_high():
    days = pd.bdate_range("2024-01-01", periods=10)
    #            before the first high |  high  | falls, recovers a bit, falls deeper | new high | a small dent, not over
    a = np.array([-0.10, 0.05, 0.10,      0.02, -0.20, 0.05, -0.10,                    0.50,      -0.06, 0.01])
    p = pd.DataFrame({"a": a, "b": np.where(np.arange(10) == 6, 0.04, 0.0)}, days)
    d = losses.slumps(p)
    assert d["low"].tolist() == [days[6], days[0], days[8]] and d["back"].tolist()[:2] == [days[7], days[2]] and pd.isna(d["back"][2])
    assert d["high"][0] == days[3] and pd.isna(d["high"][1]) and d["high"][2] == days[7]
    assert d["fall"].tolist() == pytest.approx([0.8 * 1.05 * 0.94 - 1, -0.10, -0.06])
    assert d["b"][0] == pytest.approx(0.8 * 1.05 * 0.04)
    np.testing.assert_allclose(d["a"] + d["b"], d["fall"])
    assert len(losses.slumps(p, most=1)) == 1 and len(losses.slumps(p, least=0.08)) == 2
    assert losses.slumps(p.abs()).empty and list(losses.slumps(p.abs()).columns) == ["high", "low", "back", "fall", "a", "b"]


def test_the_causes_of_every_slump_add_up(parts):
    d, eq = losses.slumps(parts, most=99, least=0.01), growth(parts)
    assert len(d) >= 3 and d["fall"].is_monotonic_increasing
    np.testing.assert_allclose(d[list(parts.columns)].sum(axis=1), d["fall"], atol=1e-12)
    assert d["fall"][0] == pytest.approx((eq / eq.cummax().clip(lower=1) - 1).min())
    span = d.sort_values("low")
    assert (span["high"].iloc[1:].to_numpy() >= span["back"].iloc[:-1].to_numpy()).all()       # none overlaps another


@pytest.mark.parametrize("unit", ["Y", "M", "D"])
def test_the_parts_of_a_period_are_its_return(parts, unit):
    eq = growth(parts)
    end = eq.groupby(eq.index.to_period(unit)).last()
    np.testing.assert_allclose(losses.by_period(parts, unit).sum(axis=1), end / end.shift(fill_value=1.0) - 1, atol=1e-12)


def test_good_and_bad_months_are_kept_apart():
    days = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-02-01", "2024-03-01"])
    d = losses.lost_and_won(pd.DataFrame({"x": [-50.0, 20.0, 40.0, -5.0], "costs": [-1.0, -1.0, -1.0, -1.0], "y": [1.0, 0.0, 0.0, 0.0]}, days))
    assert d.loc["x"].tolist() == [-35, 40, 5] and d.loc["costs"].tolist() == [-4, 0, -4]
    assert d.index.tolist() == ["costs", "y", "x"]                                     # the worst first


def test_a_paper_account_is_taken_apart_to_the_cent(tmp_path):
    db, state, held = tmp_path / "p.sqlite", paper.State(None, 1000.0), []
    q = {"GLD": paper.Quote(100, 101, 103, 1e9), "A": paper.Quote(10, 10, 12, 1e9), "B": paper.Quote(20, 21, 22, 1e9)}
    plans = (lambda has: {"GLD": 400.0, "A": 300.0, "B": -200.0, paper.CORE: 300.0}, lambda has: {"GLD": 100.0, "A": -has["A"]},
             lambda has: {"GLD": -has["GLD"]})                      # more gold and no A on the second day, no gold on the third
    for n, orders in enumerate(plans):
        day = f"2024-01-0{n + 2}"
        paper.place_orders(day, [{"symbol": s, "action": "x", "value": v, "reason": f"{s} am {n + 1}. Tag"}
                                 for s, v in orders(state.positions).items()], "vorher", db)
        state, row, fills = paper.settle_day(state, day, paper.open_orders(db).to_dict("records"), q, paper.Quote(400, 400, 404), 0.02, n,
                                             Costs(), Rules(gold=0.06))
        paper.book(state, row, fills, db)
        held.append(state.positions.get("GLD", 0.0))
    d, a = losses.settled(db), paper.table("account", db)
    np.testing.assert_allclose(d.sum(axis=1), a["equity"].diff().fillna(a["equity"][0] - 1000), atol=1e-9)
    assert held[0] == pytest.approx(412) and held[2] == 0
    assert d[losses.METAL].tolist() == pytest.approx([412 - 404, held[1] - held[0] - 101, 0.01 * held[1]])
    assert d[losses.LONG].tolist() == pytest.approx([60, 0, 0]) and d[losses.SHORT].iloc[0] == pytest.approx(-10)
    p = losses.positions(db).set_index("symbol")
    assert set(p.index) == {"A", "B"} and p.at["A", "why"] == "A am 1. Tag" and p.at["A", "why_closed"] == "A am 2. Tag"
    assert pd.isna(p.at["B", "closed"]) and p.at["B", "why_closed"] == "" and not p.at["B", "long"] and p.at["B", "euro"] < 0


@pytest.mark.parametrize("ordered, said", [({"GLD": 400.0, "A": 300.0}, "Käufe +60,00 €, Gold +8,00 €, Kosten"), ({"A": 300.0}, "Käufe +60,00 €, Kosten")])
def test_the_message_tells_gold_from_purchases(tmp_path, ordered, said):
    s = replace(strategies.GOLD, account=tmp_path / "p.sqlite")
    q = {"GLD": paper.Quote(100, 101, 103, 1e9), "A": paper.Quote(10, 10, 12, 1e9)}
    paper.place_orders("2026-12-21", [{"symbol": k, "action": "Kaufen", "value": v, "reason": "Test"} for k, v in ordered.items()], "vorher", s.account)
    paper.book(*paper.settle_day(paper.State(None, 1000.0), "2026-12-21", paper.open_orders(s.account).to_dict("records"), q,
                                 paper.Quote(400, 400, 404), 0.02, 0, Costs(), Rules(gold=0.06)), s.account)
    assert said in notify.account_text(s)


def test_an_account_without_a_settled_day_has_no_losses(tmp_path):
    assert losses.settled(tmp_path / "p.sqlite").empty and losses.positions(tmp_path / "p.sqlite").empty
