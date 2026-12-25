"""The one test of the analyst on the years 2022 to 2026, and the gate before it.

Written on 2026-12-25 and tried out on the learning years only, before any price after 2021 was looked at. The rules:

  gate   The releases of the learning years that had not been evaluated on 2026-12-25 at 13:39 (SEEN) are a fresh check.
         Every release counts the same, bought at the opening. Version 1 holds if it reaches LEAST_IC with a t-value of
         LEAST_T. Otherwise the hidden years stay closed. Version 2 becomes the main one only if it is ahead at the
         opening and at the close, and its lead at the opening has a t-value of at least LEAD_T.
  test   The learner goes on through 2022 to 2026 day by day with the same settings. It learns from a release once its 20
         trading days are over. Passed: press_model.judge() finds LEAST_IC with LEAST_T, from at least ENOUGH forecasts.
  clean  Releases from CLEAN_FROM on are shown apart. The language model was trained with texts up to January 2025
         (ai.google.dev, model card of Gemma 4), so it cannot remember what happened after them.
  bot    The forecasts are added to the scores of the bot by add_to(), nothing tuned. TIMES runs with nudged scores each:
         without them, with them, and with forecasts handed to the wrong companies, mixed anew in every run.
  worth  An own paper account is suggested only if the test is passed, the clean part reaches LEAST_IC as well, and the
         bot earned more on average with the forecasts than without them and than with the mixed-up ones.
  once   Everything is calculated once. A result that is there stays, and no rule is changed afterwards.

What the test cannot rule out: the ranking of the bot was developed on 2015 to 2025, and before CLEAN_FROM the language
model may know what happened.
"""
from __future__ import annotations

import json
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from src import machine
from src.explain import press_figures
from src.explain.progress import HIDDEN, LEARN
from src.model import press_model as pm
from src.model.press_model import HORIZON, LEAST_IC, LEAST_T, OUT
from src.storage import db

SEEN = OUT / "seen_2026-12-25.parquet"
GATE = OUT / "gate.json"
RESULT = OUT / "hidden.json"
FORECASTS = OUT / "hidden_forecasts.parquet"
TRADED = OUT / "hidden_releases.parquet"           # the releases of the hidden years that are worth reading

FIRST, CLEAN_FROM = pd.Timestamp("2022-01-01"), pd.Timestamp("2025-02-01")
ENOUGH, LEAD_T = 20_000, 2.0
TIMES = 20
AFTER = 0.4                                        # part of a forecast that is left the day after, it fades until HORIZON


def _now() -> str:
    return f"{pd.Timestamp.now():%Y-%m-%d %H:%M}"


def _write(d: dict, path: Path) -> dict:
    db.save_text(json.dumps(d, ensure_ascii=False, indent=1), path)
    return d


def load(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


# ------------------------------------------------------------- measuring ----

def by_month(day: pd.Series, forecast: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    """Rank correlation and number of releases of every month with at least PER_MONTH of them."""
    d = pd.DataFrame({"f": forecast, "y": y, "m": pd.DatetimeIndex(day).to_period("M")}).dropna()
    g = d.groupby("m")
    out = pd.DataFrame({"n": g.size(), "ic": pd.Series({m: v["f"].corr(v["y"], method="spearman") for m, v in g}, dtype=float)})
    return out[out["n"] >= pm.PER_MONTH].dropna()


def even(ic: pd.Series, n: pd.Series) -> tuple[float, float]:
    """Mean over the months in which every release counts the same, and its t-value."""
    w = n / n.sum()
    mean = float((w * ic).sum())
    return mean, float(mean / np.sqrt((w ** 2 * (ic - mean) ** 2).sum())) if len(ic) > 1 else float("nan")


def table(d: pd.DataFrame, versions: dict[int, np.ndarray], spans: dict[str, np.ndarray]) -> list[dict]:
    """Every version, bought at the opening and at the first close, in every span. `d` needs the columns of happened()
    and happened_late(). `ic` and `t`: every month counts the same, as in the rule. `even`: every release does."""
    late, out = d.assign(**{f"y_{HORIZON}": d["late"], f"ret_{HORIZON}": d["late_ret"]}), []
    for version, f in versions.items():
        for bought, e in (("opening", d), ("close", late)):
            row: dict = {"version": version, "bought": bought}
            for span, k in spans.items():
                k = k & np.isfinite(f)
                r, m = pm.judge(e[k], f[k], HORIZON), by_month(e["day"][k], f[k], e[f"y_{HORIZON}"].to_numpy()[k])
                mean, sure = even(m["ic"], m["n"]) if len(m) else (None, None)
                row[span] = {**{q: r[q] for q in ("forecasts", "ic", "t", "best", "worst", "years")}, "even": mean, "even_t": sure}
            out.append(row)
    return out


# -------------------------------------------------------------- the gate ----

def lead(d: pd.DataFrame, one: np.ndarray, two: np.ndarray, column: str) -> tuple[float, float]:
    """How far version 2 is ahead of version 1, every release counts the same, and the t-value of it."""
    a, b = (by_month(d["day"], f, d[column].to_numpy()) for f in (one, two))
    gap = (b["ic"] - a["ic"]).dropna()
    return even(gap, a["n"].reindex(gap.index))


def judge_fresh(d: pd.DataFrame, one: np.ndarray, two: np.ndarray, fresh: np.ndarray) -> dict:
    """The gate itself. `fresh`: which releases nobody has evaluated before."""
    k = fresh & np.isfinite(one) & np.isfinite(two)
    rows = table(d, {1: one, 2: two}, {"fresh": k})
    ahead = {bought: lead(d[k], one[k], two[k], column) for bought, column in (("opening", f"y_{HORIZON}"), ("close", "late"))}
    first = rows[0]["fresh"]
    held = first["even"] is not None and first["even"] >= LEAST_IC and first["even_t"] >= LEAST_T
    better = ahead["opening"][0] > 0 and ahead["close"][0] > 0 and ahead["opening"][1] >= LEAD_T
    return {"releases": int(k.sum()), "rows": rows, "ahead": {b: {"ic": v[0], "t": v[1]} for b, v in ahead.items()},
            "held": bool(held), "main": 2 if better else 1}


def gate(log=print) -> dict:
    """Does the analyst hold on releases of the learning years it was not judged on before? Calculated once."""
    if (g := load(GATE)) is not None:
        return g
    o = pm.outcomes()
    d = pm.told(o).merge(pm.extras(), on="accession_no", how="left")
    one = pm.learn(pm.features(d).to_numpy(), d["t"].to_numpy(), d[f"y_{HORIZON}"].to_numpy(), HORIZON, pm.FEATURES).forecast
    two = pm.second(d, one, press_figures.of(o["accession_no"], LEARN))
    fresh = ~d["accession_no"].isin(pd.read_parquet(SEEN)["accession_no"]).to_numpy()
    g = _write({"made": _now(), **judge_fresh(d, one, two, fresh)}, GATE)
    r = g["rows"][0]["fresh"]
    log(f"Gegenprobe: {g['releases']} frische Texte, Zusammenhang {r['even']:+.3f} (t {r['even_t']:.1f}), "
        f"{'gehalten' if g['held'] else 'nicht gehalten'}, Hauptfassung {g['main']}")
    return g


def worth_reading() -> set[str]:
    """Releases of the hidden years whose share the bot could have traded that day, like in the learning years. Looks
    only at what was known the evening before, never at a return. Made once."""
    if not TRADED.exists():
        m = pm.panel.load_market(None)
        d = pm.decided(m, pm.panel.tradable(m))
        db.save(d.loc[d["day"] >= FIRST, ["accession_no", "symbol", "day"]], TRADED)
    return set(pd.read_parquet(TRADED, columns=["accession_no"])["accession_no"])


# -------------------------------------------------------------- the test ----

def spans(day: pd.Series) -> dict[str, np.ndarray]:
    hidden, clean = (day >= FIRST).to_numpy(), (day >= CLEAN_FROM).to_numpy()
    return {"all": hidden, "known": hidden & ~clean, "clean": clean}


def verdict(r: dict) -> str:
    if r["forecasts"] < ENOUGH:
        return "zu wenige Prognosen"
    return "bestanden" if r["ic"] >= LEAST_IC and r["t"] >= LEAST_T else "nicht bestanden"


def wrong_company(day: pd.Series, forecast: np.ndarray, seed: int) -> np.ndarray:
    """The forecasts of a month handed to other companies of the same month."""
    rng, out = np.random.default_rng(seed), np.full(len(forecast), np.nan)
    has = np.flatnonzero(np.isfinite(forecast))
    for k in pd.Series(has).groupby(pd.DatetimeIndex(day)[has].to_period("M")):
        out[k[1].to_numpy()] = forecast[rng.permutation(k[1].to_numpy())]
    return out


def evaluate(d: pd.DataFrame, x: np.ndarray, tables: pd.DataFrame, main: int, where=spans) -> tuple[dict, dict[int, np.ndarray]]:
    """Walks through all days and judges the ones in `where`. `x`: the features of `d`."""
    t, y = d["t"].to_numpy(), d[f"y_{HORIZON}"].to_numpy()
    learned = pm.learn(x, t, y, HORIZON, pm.FEATURES)
    versions = {1: learned.forecast, 2: pm.second(d, learned.forecast, tables)}
    part = where(d["day"])
    rng, mixed = np.random.default_rng(1), x.copy()
    for rows in d.groupby(pd.DatetimeIndex(d["day"]).to_period("M")).indices.values():
        mixed[rows] = x[rng.permutation(rows)]
    fake = pm.learn(mixed, t, y, HORIZON, pm.FEATURES).forecast
    nothing = pm.judge(d[part["all"]], fake[part["all"]], HORIZON)
    rows = table(d, versions, part)
    return {"rows": rows, "mixed_up": {q: nothing[q] for q in ("forecasts", "ic", "t", "best", "worst")},
            "verdict": verdict(next(r["all"] for r in rows if r["version"] == main and r["bought"] == "opening"))}, versions


def run(unread: int, log=print) -> dict:
    """The one test. `unread`: texts of the hidden years that are still to be read. It has to be none."""
    if (r := load(RESULT)) is not None:
        log(f"Die Prüfung wurde schon gerechnet, am {r['made']}: {r['verdict']}")
        return r
    g = load(GATE)
    if not g or not g["held"]:
        raise RuntimeError("Die Gegenprobe fehlt oder hat nicht gehalten")
    if unread:
        raise RuntimeError(f"Es sind noch {unread} Texte der versteckten Jahre nicht gelesen")
    years = [*LEARN, *HIDDEN]
    p = pm.prices(None)
    known = pm.decided(p.m, p.ok)
    d = pm.told(pm.happened(p, known), years).merge(pm.happened_late(p, known), on="accession_no", how="left")
    made, versions = evaluate(d, pm.features(d).to_numpy(), press_figures.of(d["accession_no"], years), g["main"])
    r = {"made": _now(), "last_day": f"{p.m.days[-1]:%Y-%m-%d}", "main": g["main"], "rule": {"enough": ENOUGH, "ic": LEAST_IC, "t": LEAST_T},
         "clean_from": f"{CLEAN_FROM:%Y-%m-%d}", **made}
    db.save(d[["accession_no", "symbol", "day", f"y_{HORIZON}", f"ret_{HORIZON}"]].assign(**{f"forecast_{v}": f for v, f in versions.items()}), FORECASTS)
    _write(r, RESULT)
    a = next(q["all"] for q in r["rows"] if q["version"] == r["main"] and q["bought"] == "opening")
    log(f"Prüfung 2022 bis 2026: {a['forecasts']} Prognosen, Zusammenhang {a['ic']:+.3f} (t {a['t']:.1f}), Urteil: {r['verdict']}")
    return r


# ------------------------------------------------------------ in the bot ----

def add_to(score: np.ndarray, t: np.ndarray, j: np.ndarray, forecast: np.ndarray) -> np.ndarray:
    """The scores of the bot plus the forecasts: in full on the decision day, AFTER of it on the next day, fading to
    nothing within HORIZON days. Both are in units of the usual swing of the share."""
    extra = np.zeros(score.shape, np.float32)
    fade = np.r_[1.0, AFTER * (1 - np.arange(1, HORIZON) / HORIZON)]
    for i in np.flatnonzero(np.isfinite(forecast)):
        n = min(HORIZON, len(extra) - t[i])
        extra[t[i]:t[i] + n, j[i]] = forecast[i] * np.sqrt(HORIZON) * fade[:n]
    return score + extra


def in_swings(d: pd.DataFrame, version: int) -> pd.Series:
    """The forecasts in units of the usual swing, which is what version 1 gives. Version 2 is a place between -1 and 1: it
    gets the spread version 1 had in the learning years."""
    f, before = d[f"forecast_{version}"], d["day"] < FIRST
    return f if version == 1 else f * float(d.loc[before, "forecast_1"].std() / f[before].std())


def _play(job: tuple[str, str, int, int]) -> pd.DataFrame:
    from src.portfolio import backtest, settings, simulator, strategies
    machine.stay_in_background()
    folder, name, seed, start = job
    p = Path(folder)
    a = {k: np.load(p / f"{k}.npy", mmap_mode="r") for k in ("ao", "ac", "adv", "ok", "ivol", "sector", "rf", "score")}
    bench, d, c = pd.read_pickle(p / "bench.pkl"), pd.read_pickle(p / "forecasts.pkl"), settings.load(strategies.BOT.config)
    m = SimpleNamespace(ao=a["ao"], ac=a["ac"], adv=a["adv"], sector=np.asarray(a["sector"]), bench=bench, days=bench.index, shape=a["ac"].shape)
    score = np.asarray(a["score"])
    if name != "without":
        f = d["other" if name == "other_version" else "main"].to_numpy()
        score = add_to(score, d["t"].to_numpy(), d["j"].to_numpy(), wrong_company(d["day"], f, seed) if name == "mixed_up" else f)
    if seed:
        score = backtest.nudged(score, seed)
    return simulator.simulate(m, score, np.asarray(a["ok"]), a["ivol"], start, m.shape[0], c.costs, c.rules, c.weekday, np.asarray(a["rf"])).daily


def in_the_bot(m, ok: np.ndarray, ivol: np.ndarray, rf: np.ndarray, score: np.ndarray, d: pd.DataFrame, first: pd.Timestamp,
               times: int = TIMES, workers: int = 5) -> dict:
    """Replays the bot with its frozen rules and costs from `first` on, `times` in each of the four ways. `score`: its own
    ranking, `d`: the forecasts `main` and `other` with day, t (row) and j (column)."""
    start, ways = int(m.days.searchsorted(first)), ("without", "with", "other_version", "mixed_up")
    with tempfile.TemporaryDirectory(prefix="tradingbot_") as folder:
        p = Path(folder)
        for k, v in {"ao": m.ao, "ac": m.ac, "adv": m.adv, "ok": ok, "ivol": ivol, "sector": m.sector, "rf": rf, "score": score}.items():
            np.save(p / f"{k}.npy", v)
        m.bench.to_pickle(p / "bench.pkl")
        d[["day", "t", "j", "main", "other"]].reset_index(drop=True).to_pickle(p / "forecasts.pkl")
        jobs = [(folder, name, seed, start) for name in ways for seed in range(times)]
        with ProcessPoolExecutor(min(workers, os.cpu_count() or 1)) as pool:
            got = list(pool.map(_play, jobs))
    out: dict = {}
    for name in ways:
        runs = [g for g, job in zip(got, jobs) if job[1] == name]
        days = runs[0].index
        n = (days[-1] - days[0]).days / 365.25
        gain = [float(g["equity"].iloc[-1] ** (1 / n) - 1) for g in runs]
        year = pd.concat([(1 + g["ret"]).groupby(g.index.year).prod() - 1 for g in runs], axis=1).mean(axis=1)
        out[name] = {"per_year": float(np.mean(gain)), "low": min(gain), "high": max(gain), "cost": float(np.mean([g["cost"].sum() / n for g in runs])),
                     "loss": float(np.mean([(g["equity"] / g["equity"].cummax() - 1).min() for g in runs])), "years": {str(k): float(v) for k, v in year.items()}}
    spy = m.bench["ao"].reindex(days)
    out["index"] = {"per_year": float((spy.iloc[-1] / spy.iloc[0]) ** (1 / n) - 1), "loss": float((spy / spy.cummax() - 1).min())}
    return {"from": f"{days[0]:%Y-%m-%d}", "to": f"{days[-1]:%Y-%m-%d}", "times": times, "runs": out}


def worth_an_account(r: dict) -> bool:
    clean = next(q["clean"] for q in r["rows"] if q["version"] == r["main"] and q["bought"] == "opening")
    runs = r["bot"]["runs"]
    return bool(r["verdict"] == "bestanden" and clean["ic"] is not None and clean["ic"] >= LEAST_IC
                and runs["with"]["per_year"] > max(runs["without"]["per_year"], runs["mixed_up"]["per_year"]))


def run_in_the_bot(log=print) -> dict:
    """Second part of the test: what the forecasts would have been worth to the bot. Needs the graphics card."""
    from src.features import model_input
    from src.model import ranking
    from src.model.table import make_table
    from src.portfolio import backtest, simulator
    r = load(RESULT)
    if r is None or "bot" in r:
        return r or {}
    x = model_input.build(read=backtest.READ)
    score = backtest.score_of(ranking.rank_companies(make_table(x), x.y, x.ok, x.m.days))
    d = pd.read_parquet(FORECASTS)
    d = d[d["symbol"].isin(x.m.ids)].reset_index(drop=True)
    d = d.assign(t=x.m.days.get_indexer(d["day"]), j=d["symbol"].map({s: i for i, s in enumerate(x.m.ids)}).to_numpy(),
                 main=in_swings(d, r["main"]), other=in_swings(d, 3 - r["main"]))
    r["bot"] = in_the_bot(x.m, x.ok, x.ivol, simulator.money_market(x.m.days), score, d, FIRST)
    r["worth_an_account"] = worth_an_account(r)
    _write(r, RESULT)
    a, b = (r["bot"]["runs"][k]["per_year"] for k in ("without", "with"))
    log(f"Im Bot seit 2022: {a:.1%} ohne, {b:.1%} mit den Prognosen pro Jahr. Eigenes Übungskonto {'lohnt sich' if r['worth_an_account'] else 'lohnt sich nicht'}")
    return r
