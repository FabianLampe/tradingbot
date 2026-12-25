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


@pytest.mark.parametrize("made", ["outcomes", "extras"])
def test_no_price_of_the_hidden_years(monkeypatch, tmp_path, made):
    monkeypatch.setattr(pm, "OUTCOMES", tmp_path / "none.parquet")
    monkeypatch.setattr(pm, "EXTRAS", tmp_path / "none.parquet")
    asked = []

    def stop(until):
        asked.append(until)
        raise RuntimeError("enough")
    monkeypatch.setattr(pm.panel, "load_market", stop)
    with pytest.raises(RuntimeError):
        getattr(pm, made)()
    assert asked == ["2021-12-31"] and max(pm.LEARN) == 2021


def test_rule_for_success():
    r = {"forecasts": 40_000, "ic": 0.02, "t": 3.0}
    assert pm.verdict(r) == "bestanden"
    assert pm.verdict({**r, "forecasts": 5000}) == "zu früh" and pm.verdict({**r, "t": 1.0}) == "nicht bestanden"


def test_rank_looks_only_back():
    t = np.repeat(np.arange(400), 5)
    v = RNG.normal(size=len(t))
    later = np.where(t > 300, v + 100, v)
    a, b = pm.past_rank(v, t), pm.past_rank(later, t)
    np.testing.assert_array_equal(a[t <= 300], b[t <= 300])
    assert (b[t == 301] == 1).all() and (a[t < 60] == 0).all() and abs(a).max() <= 1        # 300 releases before the first rank
    v[-1] = np.nan
    assert pm.past_rank(v, t)[-1] == 0


def releases(*rows):
    return pd.DataFrame([{"symbol": s, "known_at": pd.Timestamp(day, tz="UTC")} for s, day in rows])


def test_an_extra_release_does_not_hide_the_quarter_before():
    d = releases(("A", "2015-05-01"), ("A", "2015-02-01"), ("A", "2015-04-15"), ("B", "2015-02-01"), ("A", "2016-05-01"))
    got = pm.quarter_before(d, np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
    assert got[0] == 2 and got[2] == 2 and np.isnan(got[[1, 3, 4]]).all()


def test_cash_flow_of_the_single_quarter():
    d = releases(("A", "2015-05-01"), ("A", "2015-08-01"), ("B", "2015-08-01"), ("A", "2015-11-01"))
    f = pd.DataFrame({"cash_now": [10.0, 25.0, 25.0, np.nan], "cash_ago": [8.0, 30.0, 30.0, 1.0], "cash_months": [3.0, 6.0, 6.0, 9.0]})
    now, ago = pm.quarter_cash(d, f)
    assert now[:2].tolist() == [10, 15] and ago[:2].tolist() == [8, 22] and np.isnan(now[2:]).all()


def test_figures_point_the_right_way(monkeypatch):
    monkeypatch.setattr(pm, "LEAST_PAST", 1)
    d = releases(*[(s, "2015-05-01") for s in "ABC"]).assign(t=[1, 2, 3], quoted=10.0)
    f = pd.DataFrame({"sales_now": [100.0, 110, 90], "sales_ago": 100.0, "profit_now": [5.0, 9, 1], "profit_ago": 5.0, "operating_now": [8.0, 12, 2],
                      "operating_ago": 8.0, "cash_now": [6.0, 9, 3], "cash_ago": 6.0, "per_share_now": [1.0, 2, 0], "per_share_ago": 1.0, "cash_months": 3.0})
    x = pm.figure_features(d, f)
    assert (x.loc[1, ["sales", "profit", "margin", "cash", "profit_way", "cash_way", "profit_per_price"]] == 1).all()
    assert (x.loc[2, ["sales", "profit", "margin", "cash", "profit_way", "cash_way", "profit_per_price"]] == -1).all()
    assert (x.loc[0] == 0).all()


def test_both_versions_are_judged_on_the_same_releases(monkeypatch):
    x, t, y, day = world(0.2, days=2400)
    d = pd.DataFrame({"accession_no": np.arange(len(t)), "t": t, "day": day, f"y_{pm.HORIZON}": y, f"ret_{pm.HORIZON}": y / 100})
    first = np.where(t > 300, x[:, 1] - x[:, 2], np.nan)
    monkeypatch.setattr(pm, "extras", lambda: pd.DataFrame({"accession_no": d["accession_no"], "quoted": 10.0, "late": -y, "late_ret": -y / 100}))
    monkeypatch.setattr(pm, "second", lambda d, f, tables: np.where(t > 500, f, np.nan))
    monkeypatch.setattr(pm, "outcomes", lambda: d)
    monkeypatch.setattr(pm.press_figures, "of", lambda wanted, years: None)
    rows = pm.check(d, first)
    assert [(q["version"], q["bought"]) for q in rows] == [(1, "opening"), (1, "close"), (2, "opening"), (2, "close")]
    assert rows[0]["all"] == rows[2]["all"] and rows[0]["all"]["forecasts"] < np.isfinite(first).sum()
    assert rows[0]["all"]["ic"] > 0.1 and rows[1]["all"]["ic"] < -0.1 and set(rows[0]) == {"version", "bought", *pm.SPANS}
