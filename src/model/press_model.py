"""Learns, day by day, which answers of the questionnaire matter for the price afterwards.

The learner walks through time like the bot would have. On every trading day it
  1. looks at the forecasts whose outcome has become known by now and corrects its weights,
  2. forgets old experience a little (half of it after HALF_LIFE trading days),
  3. forecasts the companies that published results since the day before.
It never sees an outcome before it happened, so every forecast is an honest one.

What is forecast: the return from the opening auction on the decision day until HORIZON trading days later, without
the part explained by the market, the sector and the beta, in units of the usual swing of the share.

LEARNING YEARS ONLY. No price from 2022 on is loaded here, see END. The hidden years are walked through once, later, with
the same learn() and these settings. All settings and the rule for success were written down on 2026-12-23 before the
first result was calculated:

  success = at least ENOUGH forecasts, and the monthly rank correlation between forecast and outcome over HORIZON days
            is at least LEAST_IC with a t-value of at least LEAST_T.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

import config
from src.data import calendar, sec_events
from src.explain.press_reader import CHOICES, FACTS, MARKS, VERSION
from src.explain.progress import ANSWERS, LEARN
from src.features import panel
from src.model.table import newey_west_t
from src.storage import db

END = "2021-12-31"                       # the last price the learning may see
HORIZON, OTHERS = 20, (5, 60)            # trading days: the one that counts, and two to look at
HALF_LIFE = 750                          # trading days, about three years
CAUTION = 500.0                          # so many imagined releases without any effect are mixed into the experience
ENOUGH, LEAST_IC, LEAST_T = 30_000, 0.015, 2.5
PER_MONTH = 20                           # months with fewer forecasts are left out of the judgement
EARLIER = 200                            # days: an answer this old still is the quarter before

OUT = config.DATA_DIR / "results" / "analyst"
OUTCOMES = config.DATA_DIR / "models" / "press_outcomes.parquet"
CHANGES = ["sales", "profit", "margins", "demand", "outlook"]
GUIDANCE = [g for g in CHOICES["guidance"] if g != "none"]
FEATURES = [*MARKS, *FACTS, *(f"guidance_{g}" for g in GUIDANCE), *(f"change_{k}" for k in CHANGES)]
LABELS = {"sales": "Umsatz", "profit": "Gewinn", "margins": "Marge", "demand": "Nachfrage", "outlook": "Ausblick", "cash_flow": "Geldzufluss",
          "debt": "Schulden", "costs": "Kosten", "breadth": "Stärke in allen Bereichen", "payout": "Dividende und Rückkauf",
          "results": "enthält Quartalszahlen", "unusual_gain": "einmaliger Gewinn", "unusual_cost": "einmalige Kosten",
          "guidance_raised": "Prognose erhöht", "guidance_lowered": "Prognose gesenkt", "guidance_confirmed": "Prognose bestätigt",
          "guidance_first_given": "erste Prognose", "guidance_mixed": "Prognose teils höher, teils tiefer",
          **{f"change_{k}": f"{n} besser als im Quartal davor" for k, n in
             {"sales": "Umsatz", "profit": "Gewinn", "margins": "Marge", "demand": "Nachfrage", "outlook": "Ausblick"}.items()}}


# ------------------------------------------------------------ what happened ----

def outcomes() -> pd.DataFrame:
    """For every release of the learning years: company, decision day (t = its number) and later returns. Made once."""
    if OUTCOMES.exists():
        return pd.read_parquet(OUTCOMES)
    m = panel.load_market(END)
    assert m.days[-1] <= pd.Timestamp(END), "prices of the hidden years"
    ok = panel.tradable(m)
    res, beta = panel.residual_returns(m, device="cpu")              # the graphics card is busy reading
    ivol = np.maximum(panel.lag(panel.roll_std(res, 63, 30)), 0.004)
    ev = sec_events.load()
    col = {s: i for i, s in enumerate(m.ids)}
    ev = ev[(ev["item"] == "2.02") & ev["symbol"].isin(col)].drop_duplicates(["accession_no", "symbol"])
    day = calendar.decision_day(ev["known_at"], pd.Series(False, index=ev.index), m.days)
    ev = ev[day.notna().to_numpy()]
    t, j = m.days.get_indexer(day.dropna()), ev["symbol"].map(col).to_numpy()
    d = pd.DataFrame({"accession_no": ev["accession_no"].to_numpy(), "symbol": ev["symbol"].to_numpy(),
                      "known_at": ev["known_at"].to_numpy(), "day": m.days[t], "t": t})
    for h in (HORIZON, *OTHERS):
        e = panel.neutral(panel.forward_returns(m, h), beta, m.sector, ok)[t, j]
        d[f"ret_{h}"] = e
        d[f"y_{h}"] = np.clip(e / (ivol[t, j] * np.sqrt(h)), -4, 4)
    d = d[ok[t, j]].drop_duplicates("accession_no").reset_index(drop=True)
    OUTCOMES.parent.mkdir(parents=True, exist_ok=True)
    db.save(d, OUTCOMES)
    return d


# ----------------------------------------------------------- what was said ----

def answers(years=LEARN) -> pd.DataFrame:
    files = [p for p in ANSWERS.glob("*.parquet") if int(p.stem.split("_")[0]) in years]
    if not files:
        return pd.DataFrame(columns=["accession_no", "version", "ok"])
    d = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
    return d[d["ok"].astype(bool) & (d["version"] == VERSION)].drop_duplicates("accession_no")


def features(a: pd.DataFrame) -> pd.DataFrame:
    """Numbers of the questionnaire, and what changed since the quarter before. Needs symbol and known_at.
    A release without results (`results` false) counts as saying nothing."""
    order, a = a.index, a.sort_values(["symbol", "known_at"])
    has = a["results"].astype(bool)
    x = pd.DataFrame(index=a.index)
    for k in MARKS:
        x[k] = pd.to_numeric(a[k]).fillna(0).where(has, 0) / 2
    for k in FACTS:
        x[k] = a[k].fillna(False).astype(float)
    for g in GUIDANCE:
        x[f"guidance_{g}"] = (a["guidance"] == g).astype(float)
    told = a[has]                                       # only releases with results have a quarter before
    by = told.groupby("symbol")
    gap = by["known_at"].diff().dt.days
    for k in CHANGES:
        diff = x.loc[told.index, k] - x.loc[told.index, k].groupby(told["symbol"]).shift()
        x[f"change_{k}"] = diff.where((gap >= 45) & (gap <= EARLIER)).reindex(a.index).fillna(0.0) / 2
    return x.loc[order, FEATURES].astype(float)


# ------------------------------------------------------------- learning ----

@dataclass
class Learned:
    forecast: np.ndarray                 # one per release, NaN as long as there is no experience
    weights: pd.DataFrame                # one row per month: what it believed then


def learn(x: np.ndarray, t: np.ndarray, y: np.ndarray, horizon: int, names: list[str], caution: float = CAUTION,
          half_life: float = HALF_LIFE, least: int = 200) -> Learned:
    """Walk through the days. `t`: number of the decision day, `y`: outcome, known from the opening of day t + horizon on.
    The decision is made before the opening, so it may be used from day t + horizon + 1 on."""
    z = np.column_stack([np.ones(len(x)), x])
    n, keep = z.shape[1], 0.5 ** (1 / half_life)
    a, b, seen = np.zeros((n, n)), np.zeros(n), 0
    prior = np.diag(np.r_[1e-3, np.full(n - 1, x.var(axis=0).mean())]) * caution          # the average itself is free
    forecast, log = np.full(len(z), np.nan), []
    usable = np.isfinite(y)
    due: dict[int, list[int]] = {}
    for i in np.flatnonzero(usable):
        due.setdefault(int(t[i]) + horizon + 1, []).append(i)
    now: dict[int, list[int]] = {}
    for i, d in enumerate(t):
        now.setdefault(int(d), []).append(i)
    w = np.zeros(n)
    for d in range(int(t.min()), int(t.max()) + 1) if len(t) else ():
        a *= keep
        b *= keep
        if new := due.get(d):
            a += z[new].T @ z[new]
            b += z[new].T @ y[new]
            seen += len(new)
            w = np.linalg.solve(a + prior, b)
        if seen >= least:
            if d in now:
                forecast[now[d]] = z[now[d]] @ w
            if (d - int(t.min())) % 21 == 0:
                log.append((d, seen, *w[1:]))
    return Learned(forecast, pd.DataFrame(log, columns=["t", "seen", *names]))


# ------------------------------------------------------------- judging ----

def monthly_ic(forecast: np.ndarray, y: np.ndarray, day: pd.Series) -> pd.Series:
    """Rank correlation of forecast and outcome, month by month."""
    d = pd.DataFrame({"f": forecast, "y": y, "m": pd.DatetimeIndex(day).to_period("M")}).dropna()
    g = d.groupby("m")
    d = d[g["f"].transform("size") >= PER_MONTH]
    out = {m: v["f"].rank().corr(v["y"].rank()) for m, v in d.groupby("m") if v["f"].nunique() > 1}
    return pd.Series(out, dtype=float).dropna()


def t_value(ic: pd.Series, lags: int) -> float:
    """newey_west_t wants 60 values, here two years of months must do."""
    x = ic.to_numpy()
    if len(x) >= 60:
        return newey_west_t(x, lags)
    return float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))) if len(x) >= 12 else float("nan")


def judge(d: pd.DataFrame, forecast: np.ndarray, h: int) -> dict:
    ic = monthly_ic(forecast, d[f"y_{h}"].to_numpy(), d["day"])
    v = pd.DataFrame({"f": forecast, "r": d[f"ret_{h}"].to_numpy(), "m": pd.DatetimeIndex(d["day"]).to_period("M")}).dropna()
    v = v[v.groupby("m")["f"].transform("size") >= PER_MONTH]
    place = v.groupby("m")["f"].rank(pct=True) if len(v) else v["f"]
    best, worst = v.loc[place > 0.8, "r"].mean(), v.loc[place <= 0.2, "r"].mean()
    return {"forecasts": int(len(v)), "months": int(len(ic)), "ic": float(ic.mean()) if len(ic) else None,
            "t": t_value(ic, 1 + h // 21), "best": float(best), "worst": float(worst),
            "years": {str(y): float(g.mean()) for y, g in ic.groupby(ic.index.year)}}


def verdict(r: dict) -> str:
    if r["forecasts"] < ENOUGH:
        return "zu früh"
    return "bestanden" if r["ic"] >= LEAST_IC and r["t"] >= LEAST_T else "nicht bestanden"


def update(log=print) -> dict:
    """Learn from everything read so far and store what came out for the dashboard."""
    a = answers()
    d = outcomes().merge(a.drop(columns=["known_at", "cik"]), on="accession_no")
    d = d.sort_values(["t", "accession_no"]).reset_index(drop=True)
    if len(d) < 1000:
        log(f"Lernen: erst {len(d)} Texte, zu wenig")
        return {}
    x = features(d).to_numpy()
    t = d["t"].to_numpy()
    out = {"read": int(len(a)), "used": int(len(d)), "horizon": HORIZON, "made": f"{pd.Timestamp.now():%Y-%m-%d %H:%M}",
           "rule": {"enough": ENOUGH, "ic": LEAST_IC, "t": LEAST_T}, "horizons": {}}
    for h in (HORIZON, *OTHERS):
        got = learn(x, t, d[f"y_{h}"].to_numpy(), h, FEATURES)
        out["horizons"][str(h)] = judge(d, got.forecast, h)
        if h == HORIZON:
            main = got
    # the same with answers handed to the wrong companies of the same month: must find nothing
    rng, mixed = np.random.default_rng(1), x.copy()
    for rows in d.groupby(pd.DatetimeIndex(d["day"]).to_period("M")).indices.values():
        mixed[rows] = x[rng.permutation(rows)]
    fake = learn(mixed, t, d[f"y_{HORIZON}"].to_numpy(), HORIZON, FEATURES)
    out["mixed_up"] = judge(d, fake.forecast, HORIZON)
    spread = x.std(axis=0)
    last = main.weights.iloc[-1][FEATURES].astype(float) if len(main.weights) else pd.Series(0.0, index=FEATURES)
    out["weights"] = {LABELS[k]: float(last[k] * s) for k, s in zip(FEATURES, spread)}      # effect of a usual difference
    out["verdict"] = verdict(out["horizons"][str(HORIZON)])
    OUT.mkdir(parents=True, exist_ok=True)
    db.save(d[["accession_no", "symbol", "day", f"y_{HORIZON}", f"ret_{HORIZON}"]].assign(forecast=main.forecast), OUT / "forecasts.parquet")
    db.save(main.weights, OUT / "weights.parquet")
    (OUT / "status.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    r = out["horizons"][str(HORIZON)]
    log(f"Lernen: {len(d)} Texte, {r['forecasts']} Prognosen, Zusammenhang {r['ic'] or 0:+.3f} (t {r['t']:.1f}), Urteil: {out['verdict']}")
    return out
