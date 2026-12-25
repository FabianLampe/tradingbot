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

Added on 2026-12-25, after that rule was met for the first time. Nothing above was changed:
  * a stricter look: what is left if one buys at the first close instead of the opening,
  * version 2, which also learns from the figures in the tables. It was the best of about 35 variants on 2013 to 2018
    (0.096 instead of 0.072) and no better than version 1 on 2019 to 2021 (0.077 instead of 0.085), looked at once.
    So version 1 stays the one that counts, version 2 only runs along. Do not tune it any further on these years.
  * the texts had been read from January to December, not at random: almost nothing of November and December was known
    by then. These releases are a fresh check of both versions, its rule stands in ERGEBNISSE.md.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

import config
from src.data import calendar, sec_events
from src.explain import press_figures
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
SPANS = {"all": (2012, 2021), "chosen_on": (2013, 2018), "confirmed_on": (2019, 2021)}      # years version 2 was chosen and checked on
WINDOW, LEAST_PAST = 250, 300            # trading days a figure is compared with, and how many releases that takes at least

OUT = config.DATA_DIR / "results" / "analyst"
OUTCOMES = config.DATA_DIR / "models" / "press_outcomes.parquet"
EXTRAS = config.DATA_DIR / "models" / "press_extras.parquet"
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

@dataclass
class Prices:
    m: panel.Market
    ok: np.ndarray                       # which shares were tradable, one row per day
    beta: np.ndarray
    ivol: np.ndarray                     # their usual swing per day


def prices(end: str | None = END) -> Prices:
    """Prices of the learning years. Only the one test, press_exam.run(), asks for all of them (`end` = None)."""
    m = panel.load_market(end)
    assert end is None or m.days[-1] <= pd.Timestamp(end), "prices of the hidden years"
    res, beta = panel.residual_returns(m, device="cpu")              # the graphics card is busy reading
    return Prices(m, panel.tradable(m), beta, np.maximum(panel.lag(panel.roll_std(res, 63, 30)), 0.004))


def decided(m: panel.Market, ok: np.ndarray) -> pd.DataFrame:
    """Every release of a share that was tradable on its decision day. `t` and `j`: row and column in the tables of prices."""
    ev = sec_events.load()
    col = {s: i for i, s in enumerate(m.ids)}
    ev = ev[(ev["item"] == "2.02") & ev["symbol"].isin(col)].drop_duplicates(["accession_no", "symbol"])
    day = calendar.decision_day(ev["known_at"], pd.Series(False, index=ev.index), m.days)
    ev = ev[day.notna().to_numpy()]
    t, j = m.days.get_indexer(day.dropna()), ev["symbol"].map(col).to_numpy()
    d = pd.DataFrame({"accession_no": ev["accession_no"].to_numpy(), "symbol": ev["symbol"].to_numpy(),
                      "known_at": ev["known_at"].to_numpy(), "day": m.days[t], "t": t, "j": j})
    return d[ok[t, j]].drop_duplicates("accession_no").reset_index(drop=True)


def happened(p: Prices, d: pd.DataFrame) -> pd.DataFrame:
    """The later returns of these releases, bought at the opening of the decision day."""
    t, j = d["t"].to_numpy(), d["j"].to_numpy()
    d = d.drop(columns="j")
    for h in (HORIZON, *OTHERS):
        e = panel.neutral(panel.forward_returns(p.m, h), p.beta, p.m.sector, p.ok)[t, j]
        d[f"ret_{h}"] = e
        d[f"y_{h}"] = np.clip(e / (p.ivol[t, j] * np.sqrt(h)), -4, 4)
    return d


def happened_late(p: Prices, d: pd.DataFrame) -> pd.DataFrame:
    """The quoted price of the day before, and the return if one buys at the close of the decision day instead of its
    opening. More than half of the return falls into these first hours."""
    t, j = d["t"].to_numpy(), d["j"].to_numpy()
    r = np.full(p.m.shape, np.nan, np.float32)
    r[:-HORIZON] = pd.DataFrame(p.m.ac).ffill().to_numpy()[HORIZON:] / p.m.ac[:-HORIZON] - 1   # gone in between: last price
    e = panel.neutral(r, p.beta, p.m.sector, p.ok)[t, j]
    return pd.DataFrame({"accession_no": d["accession_no"].to_numpy(), "quoted": panel.quoted_price(p.m)[t, j], "late_ret": e,
                         "late": np.clip(e / (p.ivol[t, j] * np.sqrt(HORIZON)), -4, 4)})


def outcomes() -> pd.DataFrame:
    """For every release of the learning years: company, decision day (t = its number) and later returns. Made once."""
    if OUTCOMES.exists():
        return pd.read_parquet(OUTCOMES)
    p = prices()
    d = happened(p, decided(p.m, p.ok))
    OUTCOMES.parent.mkdir(parents=True, exist_ok=True)
    db.save(d, OUTCOMES)
    return d


def extras() -> pd.DataFrame:
    """happened_late() for the releases of the learning years. Made once."""
    if EXTRAS.exists():
        return pd.read_parquet(EXTRAS)
    p = prices()
    d = happened_late(p, decided(p.m, p.ok))
    db.save(d, EXTRAS)
    return d


# ----------------------------------------------------------- what was said ----

def answers(years=LEARN) -> pd.DataFrame:
    files = [p for p in ANSWERS.glob("*.parquet") if int(p.stem.split("_")[0]) in years]
    if not files:
        return pd.DataFrame(columns=["accession_no", "version", "ok"])
    d = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
    return d[d["ok"].astype(bool) & (d["version"] == VERSION)].drop_duplicates("accession_no")


def told(o: pd.DataFrame, years=LEARN) -> pd.DataFrame:
    """The releases `o` that were read, with their answers, in the order of time."""
    d = o.merge(answers(years).drop(columns=["known_at", "cik"], errors="ignore"), on="accession_no")
    return d.sort_values(["t", "accession_no"]).reset_index(drop=True)


def features(a: pd.DataFrame) -> pd.DataFrame:
    """Numbers of the questionnaire, and what changed since the quarter before. Needs symbol and known_at.
    A release without results (`results` false) counts as saying nothing.

    Known flaw, left as it is because the settings are fixed: after an extra release in between (less than 45 days old)
    the quarter before is not found, 5 % of the texts. Corrected, the result is the same (0.071 instead of 0.072)."""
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


# ------------------------------------------------ version 2: the figures ----

def _utc(when: pd.Series) -> pd.Series:
    return pd.Series(pd.DatetimeIndex(when).tz_convert("UTC").tz_localize(None).astype("datetime64[ns]"))


def quarter_before(d: pd.DataFrame, v: np.ndarray) -> np.ndarray:
    """The value of the company's last release that is 45 to EARLIER days older. Extra releases in between do no harm."""
    k = pd.DataFrame({"symbol": d["symbol"].to_numpy(), "when": _utc(d["known_at"]), "v": v, "row": np.arange(len(d))}).sort_values("when")
    old = k.dropna(subset=["v"])[["symbol", "when", "v"]].rename(columns={"v": "before"})
    got = pd.merge_asof(k.assign(when=k["when"] - pd.Timedelta(days=45)), old, on="when", by="symbol", tolerance=pd.Timedelta(days=EARLIER - 45))
    return got.sort_values("row")["before"].to_numpy(float)


def past_rank(v: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Where a value stands among the releases of the WINDOW trading days before, from -1 to 1. Missing or too early: 0."""
    order = np.argsort(t, kind="stable")
    t, x, out = t[order], v[order], np.zeros(len(v))
    for day in np.unique(t):
        a, b, c = np.searchsorted(t, (day - WINDOW, day, day + 1))
        past = np.sort(x[a:b][np.isfinite(x[a:b])])
        if len(past) >= LEAST_PAST:
            place = (np.searchsorted(past, x[b:c], "left") + np.searchsorted(past, x[b:c], "right")) / len(past) - 1
            out[order[b:c]] = np.where(np.isfinite(x[b:c]), place, 0.0)
    return out


def quarter_cash(d: pd.DataFrame, f: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Cash flow of the single quarter, now and a year ago. Most companies state the sum since the start of their year:
    the sum of the release before is taken off."""
    k = pd.DataFrame({"symbol": d["symbol"].to_numpy(), "when": _utc(d["known_at"]), "months": f["cash_months"].to_numpy(),
                      "now": f["cash_now"].to_numpy(), "ago": f["cash_ago"].to_numpy(), "row": np.arange(len(d))}).dropna().sort_values("when")
    old = k.assign(months=k["months"] + 3)[["symbol", "when", "months", "now", "ago"]]
    got = pd.merge_asof(k.assign(when=k["when"] - pd.Timedelta(days=45)), old, on="when", by=["symbol", "months"], suffixes=("", "_old"),
                        tolerance=pd.Timedelta(days=EARLIER - 45))
    first = got["months"] == 3
    out = np.full((2, len(d)), np.nan)
    for i, w in enumerate(("now", "ago")):
        out[i, got["row"]] = got[w].where(first, got[w] - got[f"{w}_old"])
    return out[0], out[1]


def figure_features(d: pd.DataFrame, f: pd.DataFrame) -> pd.DataFrame:
    """What the tables say, each as a past_rank. `d` needs symbol, known_at, t and quoted, `f` are its press_figures."""
    now, ago = ({k: f[f"{k}_{w}"].to_numpy(float) for k in press_figures.ITEMS} for w in ("now", "ago"))
    sales, before = (np.where(s > 0, s, np.nan) for s in (now["sales"], ago["sales"]))
    cash, cash_ago = quarter_cash(d, f)
    known = np.isfinite(cash) & np.isfinite(cash_ago)
    cash, cash_ago = np.where(known, cash, now["cash"]), np.where(known, cash_ago, ago["cash"])
    with np.errstate(divide="ignore", invalid="ignore"):
        v = {"sales": sales / before - 1, "profit": (now["profit"] - ago["profit"]) / before,
             "margin": now["operating"] / sales - ago["operating"] / before, "cash": (cash - cash_ago) / before,
             "cash_over_profit": (now["cash"] - now["profit"]) / sales,
             "profit_way": (now["profit"] - ago["profit"]) / (abs(now["profit"]) + abs(ago["profit"])),
             "cash_way": (cash - cash_ago) / (abs(cash) + abs(cash_ago)),
             "profit_per_price": (now["per_share"] - ago["per_share"]) / d["quoted"].to_numpy(float)}
    v = {k: np.where(np.isfinite(x), x, np.nan) for k, x in v.items()}
    v |= {f"change_{k}": v[k] - quarter_before(d, v[k]) for k in ("sales", "profit", "margin", "cash_way")}
    t = d["t"].to_numpy()
    return pd.DataFrame({k: past_rank(x, t) for k, x in v.items()}, index=d.index)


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


def second(d: pd.DataFrame, first: np.ndarray, tables: pd.DataFrame) -> np.ndarray:
    """Forecast of version 2: the mean of version 1 and of the same learner fed with the figures, both as past_rank.
    `tables`: the press_figures of at least these releases."""
    x = figure_features(d, tables.set_index("accession_no").reindex(d["accession_no"]))
    t = d["t"].to_numpy()
    figures = learn(x.to_numpy(), t, d[f"y_{HORIZON}"].to_numpy(), HORIZON, list(x.columns)).forecast
    return np.where(np.isfinite(first) & np.isfinite(figures), (past_rank(first, t) + past_rank(figures, t)) / 2, np.nan)


def check(d: pd.DataFrame, first: np.ndarray) -> list[dict]:
    """Both versions on the same releases, bought at the opening and at the first close, in the years of SPANS."""
    d = d.merge(extras(), on="accession_no", how="left")
    two, year, out = second(d, first, press_figures.of(outcomes()["accession_no"], LEARN)), d["day"].dt.year, []
    late = d.assign(**{f"y_{HORIZON}": d["late"], f"ret_{HORIZON}": d["late_ret"]})
    for version, f in ((1, first), (2, two)):
        for bought, e in (("opening", d), ("close", late)):
            row: dict = {"version": version, "bought": bought}
            for span, (a, b) in SPANS.items():
                k = np.isfinite(two) & year.between(a, b).to_numpy()
                r = judge(e[k], f[k], HORIZON)
                row[span] = {q: r[q] for q in ("forecasts", "ic", "t", "best", "worst")}
            out.append(row)
    return out


def update(log=print) -> dict:
    """Learn from everything read so far and store what came out for the dashboard."""
    d = told(outcomes())
    if len(d) < 1000:
        log(f"Lernen: erst {len(d)} Texte, zu wenig")
        return {}
    x = features(d).to_numpy()
    t = d["t"].to_numpy()
    out = {"read": int(len(answers())), "used": int(len(d)), "horizon": HORIZON, "made": f"{pd.Timestamp.now():%Y-%m-%d %H:%M}",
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
    rows = check(d, main.forecast)
    db.save_text(json.dumps({"made": out["made"], "used": out["used"], "spans": SPANS, "rows": rows}, ensure_ascii=False, indent=1), OUT / "checks.json")
    log("Härtetest: " + ", ".join(f"Fassung {q['version']} {'Eröffnung' if q['bought'] == 'opening' else 'Schluss'} {q['all']['ic'] or 0:+.3f}" for q in rows))
    return out
