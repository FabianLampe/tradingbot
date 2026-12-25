"""Full test of the strategies: ranking, simulation, comparison, stored for the dashboard.

The years up to 18 Dec 2025 were used to build the strategies (signals, rules and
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
from src.explain import headlines, reasons, review
from src.features import short_features
from src.model import ranking, table
from src.portfolio import hold, nasdaq, settings, simulator, strategies
from src.portfolio.builder import market_exposure
from src.portfolio.strategies import Strategy

OUT = config.DATA_DIR / "results"
START = "2015-01-02"
UNSEEN_FROM = "2025-12-19"                      # first day that was not used for development
NEWS_SIGNALS = ("Nachrichten", "peer_tone_5", "peer_news_alpha_20")
# All features that the ranking, the rules and the explanations look at. Keeping only them saves half of the memory.
READ = frozenset({f for group in ranking.PRIOR.values() for f in group} | {*reasons.FACTS, *hold.FEATURES, *short_features.NAMES})

# strategy -> name -> (changes to its rules, which ranking, only S&P 500 members?); the first one is the strategy itself
VARIANTS: dict[str, dict[str, tuple[dict, str, bool]]] = {
    strategies.BOT.name: {
        strategies.BOT.name: ({}, "voll", False),
        "Vorsichtig (Stufe 1.0)": ({"dial": 1.0}, "voll", False),
        "Offensiv (Stufe 1.5)": ({"dial": 1.5}, "voll", False),
        "Maximal (Stufe 2.0)": ({"dial": 2.0}, "voll", False),
        "Ohne Nachrichten": ({}, "ohne_news", False),
        "Ohne Leerverkäufe": ({"short_book": 0.0}, "voll", False),
        "Nur Index mit Hebel": ({"short_book": 0.0, "long_book": 0.0, "long_min": 0.0}, "voll", False),
        "Nur S&P-500-Aktien": ({}, "voll", True)},
    strategies.RISK.name: {
        strategies.RISK.name: ({}, "voll", False),
        "Immer alles in die beste Aktie": ({"bet": 1e6}, "voll", False),
        "Doppelt so große Einsätze": ({"bet": 0.5}, "voll", False),
        "Halb so große Einsätze": ({"bet": 0.125}, "voll", False),
        "Ohne Kredit": ({"credit": 0.0}, "voll", False)},
    strategies.GOLD.name: {
        strategies.GOLD.name: ({}, "voll", False),
        "Ohne Gold": ({"gold": 0.0}, "voll", False),
        "Gold immer, auch im Abwärtstrend": ({"gold_trend": False}, "voll", False),
        "Ohne Leerverkäufe": ({"short_book": 0.0}, "voll", False),
        "Marktrisiko wie beim Bot (Stufe 2.0)": ({"dial": 2.0, "max_beta": 2.0}, "voll", False)},
    strategies.HOLD.name: {
        strategies.HOLD.name: ({}, "voll", False),
        "Nachrichten sind egal": ({"strict": 1.0}, "voll", False),
        "Jede schlechte Nachricht verkauft": ({"strict": 0.0}, "voll", False),
        "Nie verkaufen": ({"keep": 1.0, "strict": 1.0}, "voll", False),
        "Nur Aktien, kein Hebel": ({"own": 1.0}, "voll", False)},
    strategies.NASDAQ.name: {
        strategies.NASDAQ.name: ({}, "voll", False),
        "Mit S&P 500 statt Nasdaq-100": ({"index": "SPY"}, "voll", False),
        "Ohne Daten zu Leerverkäufen": ({"sellers": 0.0, "crowded": np.inf}, "voll", False),
        "Ohne Bitcoin": ({"coin": 0.0}, "voll", False),
        "Ohne Gold": ({"gold": 0.0}, "voll", False),
        "Doppelte Leihgebühr": ({"borrow": 1.0}, "voll", False)},
    strategies.ANALYST.name: {
        strategies.ANALYST.name: ({}, "voll", False),
        "Ohne Analyst": ({"analyst": 0.0}, "voll", False),
        "Ohne Leerverkäufe": ({"short_book": 0.0}, "voll", False)},
}
# Each strategy 20 times more, each time with scores that are nudged by 2 % of their usual spread. At the
# edge of the lists other shares win, and the spread of the results shows how much of them is luck.
NUDGE = 0.02
LUCK = {f"Zufall {i}": ({}, "voll", False, i) for i in range(1, 21)}


def voice(rules) -> tuple[float, float]:
    """What a strategy listens to besides the common ranking: weight of the short sellers and of the own analyst."""
    return rules.sellers, rules.analyst


def score_of(r: ranking.Ranking) -> np.ndarray:
    """One number per company for choosing shares: slow signals plus timing."""
    return r.alpha(np.ones_like(r.slow), 40)


def listen(r: ranking.Ranking, x, sellers: float, analyst: float) -> ranking.Ranking:
    """The common ranking with these voices, see voice(). What the analyst expected stands in src/runtime/record.py."""
    if sellers:
        r = ranking.with_short_sellers(r, x.feats, x.ok, sellers)
    if analyst:
        from src.runtime import record
        r = ranking.with_analyst(r, analyst * record.grid(record.forecasts(), x.m))
    return r


def nudged(score: np.ndarray, seed: int) -> np.ndarray:
    push = np.random.default_rng(seed).normal(0, NUDGE * float(np.nanstd(score)), score.shape[1])
    return score + push.astype(np.float32)


def _worker(job: tuple) -> tuple[pd.DataFrame, np.ndarray | None]:
    folder, start, s, name, change, which, sp_only, *seed = job
    p = Path(folder)
    arr = {k: np.load(p / f"{k}.npy", mmap_mode="r") for k in ("ao", "ac", "adv", "ok", "sp500", "ivol", "sector", "rf")}
    c = settings.load(s.config)
    rules = replace(c.rules, **change)
    bench = pd.read_pickle(p / f"bench_{rules.index}.pkl")
    m = SimpleNamespace(ao=arr["ao"], ac=arr["ac"], adv=arr["adv"], sector=np.asarray(arr["sector"]),
                        bench=bench, days=bench.index, shape=arr["ac"].shape)
    ok = np.asarray(arr["ok"]) & (np.asarray(arr["sp500"]) if sp_only else True)
    score = np.load(p / f"score_{voice(rules) if which == 'voll' else which}.npy")
    res = simulator.simulate(m, nudged(score, seed[0]) if seed else score, ok, arr["ivol"], start, m.shape[0], c.costs,
                             rules, c.weekday, np.asarray(arr["rf"]), legs=pd.read_pickle(p / "legs.pkl"),
                             news=np.load(p / "news.npy", mmap_mode="r") if rules.own else None,
                             shorted=np.load(p / "shorted.npy", mmap_mode="r") if rules.borrow else None)
    return res.daily, res.weights if name == s.name else None


def simulate_all(x, scores: dict, news: np.ndarray, workers: int = 8) -> dict[str, tuple[dict[str, pd.DataFrame], np.ndarray]]:
    """Every variant in its own process; strategy -> ({name: daily table}, weights of the strategy itself).
    `scores`: the full ranking per voice() of the strategies, and the one without news."""
    m = x.m
    start = int(m.days.searchsorted(pd.Timestamp(START)))
    with tempfile.TemporaryDirectory(prefix="tradingbot_") as folder:
        p = Path(folder)
        for k, v in {"ao": m.ao, "ac": m.ac, "adv": m.adv, "ok": x.ok, "sp500": m.sp500, "ivol": x.ivol,
                     "sector": m.sector, "rf": simulator.money_market(m.days), "news": news,
                     "shorted": short_features.sold_short(x.feats)}.items():
            np.save(p / f"{k}.npy", v)
        for k, v in scores.items():
            np.save(p / f"score_{k}.npy", v)
        for index in nasdaq.INDEXES:
            nasdaq.follow(m, index).bench.to_pickle(p / f"bench_{index}.pkl")
        legs = [nasdaq.leg_prices(settings.load(s.config).rules, m.days) for s in strategies.ALL]
        pd.to_pickle({k: v for d in legs for k, v in d.items()}, p / "legs.pkl")
        jobs = [(folder, start, s, n, *v) for s in strategies.ALL for n, v in (VARIANTS[s.name] | LUCK).items()]
        with ProcessPoolExecutor(min(workers, len(jobs))) as pool:
            got = list(pool.map(_worker, jobs))
    out: dict = {s.name: ({}, None) for s in strategies.ALL}
    for (_, _, s, n, *_), (daily, weights) in zip(jobs, got):
        out[s.name][0][n] = daily
        if weights is not None:
            out[s.name] = (out[s.name][0], weights)
    return out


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


def summary(daily: dict[str, pd.DataFrame], spy: pd.Series, quality: pd.DataFrame, luck: pd.DataFrame) -> dict:
    days = next(iter(daily.values())).index
    out: dict = {"stand": str(days[-1].date()), "variants": {}, "luck": {}, "signals": {}}
    for label, (a, b) in periods(days).items():
        cut = lambda s: s[(s.index >= a) & (s.index <= b)]
        rows = {n: simulator.performance(cut(d["ret"]), cut(spy), cut(d)) for n, d in daily.items()}
        rows["S&P 500"] = simulator.performance(cut(spy.reindex(days)))
        out["variants"][label] = rows
        again = pd.Series({n: simulator.performance(cut(luck[n]))["cagr"] for n in luck})
        out["luck"][label] = {"low": again.min(), "mean": again.mean(), "high": again.max()}
        q = cut(quality)
        out["signals"][label] = {c: {"ic": float(q[c].mean()), "t": float(table.newey_west_t(
            q[c].dropna().to_numpy(), 5 if "(5" in c or c in ranking.FAST else 20))} for c in q}
    return out


def _save(s: Strategy, x, r: ranking.Ranking, score: np.ndarray, news: np.ndarray, daily: dict[str, pd.DataFrame], weights: np.ndarray,
          spy: pd.Series, quality: pd.DataFrame, out: Path) -> dict:
    """Result of one strategy with everything the dashboard shows about it."""
    luck = pd.DataFrame({n: daily.pop(n)["ret"] for n in LUCK})
    result, own, rules = summary(daily, spy, quality, luck), daily[s.name], settings.load(s.config).rules
    mine = replace(x, m=nasdaq.follow(x.m, rules.index))     # with the index this strategy follows
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({**{n: d["ret"] for n, d in daily.items()}, "S&P 500": spy.reindex(own.index)}).to_parquet(out / "returns.parquet")
    state = pd.DataFrame({"index_vol": simulator.market_volatility(mine.m.bench) * np.sqrt(252),
                          "above_trend": simulator.above_trend(mine.m.bench)}, index=x.m.days).reindex(own.index)
    state["market"] = [market_exposure(v, up, rules) for v, up in zip(state["index_vol"], state["above_trend"])]
    own.join(state).to_parquet(out / "daily.parquet")
    start = int(x.m.days.searchsorted(pd.Timestamp(START)))
    t, j = np.nonzero(weights)
    pd.DataFrame({"date": x.m.days[start + t], "symbol": np.array(x.m.ids)[j],
                  "weight": weights[t, j]}).to_parquet(out / "positions.parquet", index=False)
    n = len(own)                                             # the last opening has no return yet
    equity = own["equity"].to_numpy()
    trades = review.trades(x, r, score, weights[:n], equity, start, rules, news)
    trades.to_parquet(out / "trades.parquet", index=False)
    days = own.index
    ends = sorted({*pd.Series(range(n), days).groupby(days.year).last(), int(days.searchsorted(pd.Timestamp(UNSEEN_FROM))) - 1})
    review.portfolio(mine, weights[:n], own, start, rules, trades, ends).to_parquet(out / "portfolio.parquet", index=False)
    review.pieces(x.m, weights[:n], equity, start, [k + 1 for k in ends]).to_parquet(out / "gains.parquet", index=False)
    (out / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    if any(voice(rules)) or s is strategies.BOT:             # how good this ranking was; the others follow the one of the bot
        quality[quality.index >= START].to_parquet(out / "signals.parquet")
        review.forecast_check(x, r, score, start).to_parquet(out / "forecast.parquet", index=False)
    return result


def run(x, r: ranking.Ranking, r_without: ranking.Ranking, out: Path = OUT) -> dict[str, dict]:
    """All strategies; returns the summary of each."""
    start = int(x.m.days.searchsorted(pd.Timestamp(START)))
    voices = {s: voice(settings.load(s.config).rules) for s in strategies.ALL}
    heard = {(sellers, analyst): listen(r, x, sellers, analyst) for sellers, analyst in {(0.0, 0.0), *voices.values()}}
    scores = {v: score_of(q) for v, q in heard.items()}
    news = hold.bad_news(headlines.events_of_the_past(x.m.days, x.m.ids), x.feats, x.ok, r.parts["Nachrichten"], start)
    played = simulate_all(x, scores | {"ohne_news": score_of(r_without)}, news)
    spy, quality = simulator.benchmark(x.m), {v: signal_quality(x, q) for v, q in heard.items()}
    results = {s.name: _save(s, x, heard[v], scores[v], news, *played[s.name], spy, quality[v], out / s.results) for s, v in voices.items()}
    r.weights.to_parquet(out / "trust.parquet", index=False)
    return results
