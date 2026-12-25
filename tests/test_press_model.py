"""The learner finds what is there, finds nothing where nothing is, and never looks ahead."""
import numpy as np
import pandas as pd
import pytest

from src.model import press_model as pm

RNG = np.random.default_rng(0)


def world(effect: float, n: int = 12_000, days: int = 1500):
    x = RNG.integers(-2, 3, (n, 4)) / 2
    t = np.sort(RNG.integers(0, days, n))
    y = effect * x[:, 1] - effect * x[:, 2] + RNG.normal(size=n)
    return x, t, y, pd.Series(pd.bdate_range("2012-01-02", periods=days)[t])


def test_finds_a_weak_effect_with_the_right_sign():
    x, t, y, day = world(0.10)
    got = pm.learn(x, t, y, 20, list("abcd"))
    last = got.weights.iloc[-1]
    assert last["b"] > 0.05 and last["c"] < -0.05 and abs(last["a"]) < 0.04
    ic = pm.monthly_ic(got.forecast, y, day)
    assert ic.mean() > 0.05 and pm.t_value(ic, 1) > 3


def test_finds_nothing_in_noise():
    x, t, y, day = world(0.0)
    assert abs(pm.monthly_ic(pm.learn(x, t, y, 20, list("abcd")).forecast, y, day).mean()) < 0.03


def test_never_uses_an_outcome_before_it_is_known():
    x, t, y, _ = world(0.10)
    cut = 900
    later = y.copy()
    later[t + 20 >= cut] = 99.0                       # outcomes known at the opening of day 900 or later
    a, b = pm.learn(x, t, y, 20, list("abcd")).forecast, pm.learn(x, t, later, 20, list("abcd")).forecast
    before = t <= cut
    assert np.isfinite(a[before]).sum() > 1000
    np.testing.assert_array_equal(a[before], b[before])
    assert not np.allclose(a[t > cut + 5], b[t > cut + 5])


def test_forgets_what_no_longer_works():
    x, t, y, _ = world(0.10)
    y = np.where(t < 700, y, y - 2 * 0.10 * (x[:, 1] - x[:, 2]))       # from day 700 on the opposite is true
    w = pm.learn(x, t, y, 20, list("abcd"), half_life=150).weights.set_index("t")["b"]
    assert w[w.index < 700].iloc[-1] > 0.03 and w.iloc[-1] < -0.03


def answer(symbol, day, **kw):
    return {"symbol": symbol, "known_at": pd.Timestamp(day, tz="UTC"), "results": True, "unusual_gain": False, "unusual_cost": False,
            "guidance": "none", **{k: 0 for k in pm.MARKS}, **kw}


def test_change_compares_with_the_quarter_before_only():
    a = pd.DataFrame([answer("A", "2015-02-01", sales=2), answer("A", "2015-05-01", sales=-2, guidance="raised"),
                      answer("A", "2016-05-01", sales=2), answer("B", "2015-05-02", sales=2),
                      answer("A", "2015-04-10", sales=1, results=False)])
    x = pm.features(a)
    assert x["change_sales"].tolist() == [0, -1, 0, 0, 0]
    assert x.loc[1, "guidance_raised"] == 1 and x.loc[4, "sales"] == 0 and list(x.columns) == pm.FEATURES
    assert set(pm.LABELS) == set(pm.FEATURES)


def test_no_price_of_the_hidden_years(monkeypatch, tmp_path):
    monkeypatch.setattr(pm, "OUTCOMES", tmp_path / "none.parquet")
    asked = []

    def stop(until):
        asked.append(until)
        raise RuntimeError("enough")
    monkeypatch.setattr(pm.panel, "load_market", stop)
    with pytest.raises(RuntimeError):
        pm.outcomes()
    assert asked == ["2021-12-31"] and max(pm.LEARN) == 2021


def test_rule_for_success():
    r = {"forecasts": 40_000, "ic": 0.02, "t": 3.0}
    assert pm.verdict(r) == "bestanden"
    assert pm.verdict({**r, "forecasts": 5000}) == "zu früh" and pm.verdict({**r, "t": 1.0}) == "nicht bestanden"
