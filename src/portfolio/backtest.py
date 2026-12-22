"""Full test of the strategy: ranking, simulation, comparison, stored for the dashboard.

The years up to 18 Dec 2025 were used to build the strategy (signals, rules and
costs were chosen by looking at them), so their result is optimistic. Everything
after that date was not looked at during development.
"""
from __future__ import annotations

import json
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

import config
from src.model import ranking, table
from src.portfolio import settings, simulator

OUT = config.DATA_DIR / "results"
START = "2015-01-02"
UNSEEN_FROM = "2025-12-19"                      # first day that was not used for development
NEWS_SIGNALS = ("Nachrichten", "peer_tone_5", "peer_news_alpha_20")
MAIN = "Bot"
# The one run that saw the untouched year for the first time (22 Dec 2026, rules frozen before).
# Afterwards four data errors were corrected (listed in ERGEBNISSE.md). The rules stayed the same.
FIRST_LOOK = {MAIN: 0.0677, "S&P 500": 0.0933}

# name -> (changes to the rules, which ranking, only S&P 500 members?)
VARIANTS: dict[str, tuple[dict, str, bool]] = {
    MAIN: ({}, "voll", False),
    "Vorsichtig (Stufe 1.0)": ({"dial": 1.0}, "voll", False),
    "Offensiv (Stufe 1.5)": ({"dial": 1.5}, "voll", False),
    "Maximal (Stufe 2.0)": ({"dial": 2.0}, "voll", False),
    "Ohne Nachrichten": ({}, "ohne_news", False),
    "Ohne Leerverkäufe": ({"short_book": 0.0}, "voll", False),
    "Nur Index mit Hebel": ({"short_book": 0.0, "long_book": 0.0, "long_min": 0.0}, "voll", False),
    "Nur S&P-500-Aktien": ({}, "voll", True),
}


def score_of(r: ranking.Ranking) -> np.ndarray:
    """One number per company for choosing shares: slow signals plus timing."""
    return r.alpha(np.ones_like(r.slow), 40)


def _worker(job: tuple[str, str, dict, str, bool, int]) -> tuple[str, pd.DataFrame, np.ndarray | None]:
    folder, name, change, which, sp_only, start = job
    p = Path(folder)
    arr = {k: np.load(p / f"{k}.npy", mmap_mode="r") for k in ("ao", "ac", "adv", "ok", "sp500", "ivol", "sector", "rf")}
    bench = pd.read_pickle(p / "bench.pkl")
    m = SimpleNamespace(ao=arr["ao"], ac=arr["ac"], adv=arr["adv"], sector=np.asarray(arr["sector"]),
                        bench=bench, days=bench.index, shape=arr["ac"].shape)
    s = settings.load()
    ok = np.asarray(arr["ok"]) & (np.asarray(arr["sp500"]) if sp_only else True)
    res = simulator.simulate(m, np.load(p / f"score_{which}.npy"), ok, arr["ivol"], start, m.shape[0], s.costs,
                             replace(s.rules, **change), s.weekday, np.asarray(arr["rf"]))
    return name, res.daily, res.weights if name == MAIN else None


def simulate_all(x, scores: dict[str, np.ndarray], variants=VARIANTS, workers: int = 8):
    """Every variant in its own process; returns ({name: daily table}, weights of the main variant)."""
    m = x.m
    start = int(m.days.searchsorted(pd.Timestamp(START)))
    with tempfile.TemporaryDirectory(prefix="tradingbot_") as folder:
        p = Path(folder)
        for k, v in {"ao": m.ao, "ac": m.ac, "adv": m.adv, "ok": x.ok, "sp500": m.sp500, "ivol": x.ivol,
                     "sector": m.sector, "rf": simulator.money_market(m.days)}.items():
            np.save(p / f"{k}.npy", v)
        for k, v in scores.items():
            np.save(p / f"score_{k}.npy", v)
        m.bench.to_pickle(p / "bench.pkl")
        jobs = [(folder, n, c, w, sp, start) for n, (c, w, sp) in variants.items()]
        with ProcessPoolExecutor(min(workers, len(jobs))) as pool:
            got = list(pool.map(_worker, jobs))
    weights = next((w for _, _, w in got if w is not None), None)
    return {n: d for n, d, _ in got}, weights


def signal_quality(x, r: ranking.Ranking) -> pd.DataFrame:
    """Daily rank correlation between each group's forecast and what happened next."""
    out = {}
    for name, v, h in [("Gesamt (20 Tage)", r.slow, 20), ("Gesamt (5 Tage)", r.fast, 5),
                       *[(g, p, ranking.JUDGE[ranking.speed(g)]) for g, p in r.parts.items()]]:
        out[name] = table.rank_ic(v, x.y[h], x.ok)
    return pd.DataFrame(out, index=x.m.days)


def periods(days: pd.DatetimeIndex) -> dict[str, tuple[str, str]]:
    last = str(days[-1].date())
    p = {"Entwicklung 2015-2025": (START, "2025-12-18")}
    if days[-1] >= pd.Timestamp(UNSEEN_FROM):
        p["Unberührt seit 19.12.2025"] = (UNSEEN_FROM, last)
    p["Gesamt"] = (START, last)
    return p


def summary(daily: dict[str, pd.DataFrame], spy: pd.Series, quality: pd.DataFrame) -> dict:
    days = daily[MAIN].index
    out: dict = {"stand": str(days[-1].date()), "variants": {}, "signals": {}}
    for label, (a, b) in periods(days).items():
        cut = lambda s: s[(s.index >= a) & (s.index <= b)]
        rows = {n: simulator.performance(cut(d["ret"]), cut(spy), cut(d)) for n, d in daily.items()}
        rows["S&P 500"] = simulator.performance(cut(spy.reindex(days)))
        out["variants"][label] = rows
        q = cut(quality)
        out["signals"][label] = {c: {"ic": float(q[c].mean()), "t": float(table.newey_west_t(
            q[c].dropna().to_numpy(), 5 if "(5" in c or c in ranking.FAST else 20))} for c in q}
    return out


def run(x, r: ranking.Ranking, r_without: ranking.Ranking, out: Path = OUT) -> dict:
    daily, weights = simulate_all(x, {"voll": score_of(r), "ohne_news": score_of(r_without)})
    spy = simulator.benchmark(x.m)
    q = signal_quality(x, r)
    s = summary(daily, spy, q)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({**{n: d["ret"] for n, d in daily.items()},
                  "S&P 500": spy.reindex(daily[MAIN].index)}).to_parquet(out / "returns.parquet")
    daily[MAIN].to_parquet(out / "daily.parquet")
    q[q.index >= START].to_parquet(out / "signals.parquet")
    r.weights.to_parquet(out / "trust.parquet", index=False)
    start = int(x.m.days.searchsorted(pd.Timestamp(START)))
    t, j = np.nonzero(weights)
    pd.DataFrame({"date": x.m.days[start + t], "symbol": np.array(x.m.ids)[j],
                  "weight": weights[t, j]}).to_parquet(out / "positions.parquet", index=False)
    (out / "summary.json").write_text(json.dumps(s, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    return s
