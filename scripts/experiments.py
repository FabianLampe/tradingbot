"""Model-improvement rounds with an honest evaluation protocol.

    python scripts/experiments.py --variants R4,R5,R6           # compare variants
    python scripts/experiments.py --finalize R6                 # vault test + deploy

Protocol
--------
Timeline (default):  [ dev: 36 months ][ vault: last 6 months ]

* Scores are always out-of-sample: the model is retrained every 21 trading
  days on data before the window, with a `horizon`-day embargo.
* Inside dev, walk-forward optimisation (WFO): for each 6-month block the
  trading parameters (horizon, top-N, threshold, vol target, stop, shorts,
  regime filter) are tuned on the 12 months before the block only, then
  applied blind to the block. The chained block results form the variant's
  out-of-sample equity curve (24 months), which is what variants are ranked on.
* The vault (last 6 months) is only touched by --finalize, once, for the
  chosen variant. --finalize then re-tunes on the most recent 12 months,
  trains the production model and writes config/strategy.json.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import numpy as np
import pandas as pd

import config
from leverage_sim import (SimConfig, daily_returns_panel, ensure_data, metrics,
                          objective, risk_on_series, simulate, walk_forward_scores)
from src.data import universe
from src.features import build_dataset
from src.model.predictor import Predictor

EXP_DIR = config.JOURNAL_DIR / "experiments"
EXP_DIR.mkdir(parents=True, exist_ok=True)

REGULARISED = {"max_depth": 3, "learning_rate": 0.03, "min_child_weight": 50,
               "subsample": 0.7, "colsample_bytree": 0.6, "reg_lambda": 5.0, "gamma": 0.1}

V2 = dict(cross_sectional=True, relative_label=True)
V2M = dict(cross_sectional=True, relative_label=True, momentum=True)

VARIANTS: dict[str, dict] = {
    "R4": dict(desc="v1: absolutes Ziel, Basis-Features", ds={}, kind="class"),
    "R5": dict(desc="v2: relatives Ziel + Querschnittsränge + Marktregime-Features", ds=V2, kind="class"),
    "R6": dict(desc="v2 + Momentum-Faktoren", ds=V2M, kind="class"),
    "R7": dict(desc="v2 + Momentum + stark regularisiertes XGBoost", ds=V2M, kind="class",
               params=REGULARISED),
    "R8": dict(desc="Ranking-Ziel (rank:pairwise) + Momentum + Querschnitt",
               ds=dict(cross_sectional=True, momentum=True), kind="rank"),
    "B1": dict(desc="Ohne ML: SPY halten, Hebel per Vola-Ziel + Regime", ds={}, kind="rule",
               rule="spy", grid="spy"),
    "B2": dict(desc="Ohne ML: 12-Monats-Momentum-Ranking", ds=dict(momentum=True), kind="rule",
               rule="momentum"),
    "R9": dict(desc="Ranking-Ziel + Momentum + Regularisierung", ds=dict(cross_sectional=True, momentum=True),
               kind="rank", params={**REGULARISED, "min_child_weight": 50}),
    "R10": dict(desc="Ensemble: R7 gemittelt über Horizonte 5/10/20", ds=V2M, kind="ensemble",
                members="R7"),
    "B3": dict(desc="Ohne ML: Momentum-Ranking mit robustem Raster", ds=dict(momentum=True),
               kind="rule", rule="momentum", grid="robust"),
    "S1": dict(desc="Einzelaktien: R7-Modell, aggressives Profil", ds=V2M, kind="class",
               params=REGULARISED, grid="aggr", reuse="R7"),
    "S2": dict(desc="Einzelaktien: Momentum ohne ML, aggressives Profil", ds=dict(momentum=True),
               kind="rule", rule="momentum", grid="aggr"),
    "S3": dict(desc="Einzelaktien: R7-Modell, robustes Raster", ds=V2M, kind="class",
               params=REGULARISED, grid="robust", reuse="R7"),
    "R11": dict(desc="R7 mit kleinem robustem Parameter-Raster", ds=V2M, kind="class",
                params=REGULARISED, grid="robust", reuse="R7"),
}

GRID_SPY = {"top_n": [1], "min_score": [0.0], "target_vol": [0.10, 0.15, 0.20, 0.25, 0.30, 0.40],
            "stop_loss": [0.07, 1.0], "allow_short": [False], "regime": ["off", "cash", "cap1"]}
GRID_AGGR = {"top_n": [3, 5, 8], "min_score": [0.0, 0.2], "target_vol": [0.30, 0.45, 0.60, 0.80],
             "stop_loss": [0.10, 1.0], "allow_short": [False, True], "regime": ["cash", "cap1"]}
GRID_ROBUST = {"top_n": [2, 3], "min_score": [0.1], "target_vol": [0.15, 0.25, 0.40],
               "stop_loss": [0.07], "allow_short": [False], "regime": ["cash", "cap1"]}

GRID = {
    "top_n": [1, 2, 3, 5],
    "min_score": [0.0, 0.1, 0.2],
    "target_vol": [0.15, 0.25, 0.40, 0.60],
    "stop_loss": [0.07, 1.0],
    "allow_short": [False, True],
    "regime": ["off", "cash", "cap1"],
}


# ------------------------------------------------------------ workers ----

_W: dict = {}


def _init_worker(pivots, rets, risk_on, max_dd_ok=0.25):
    _W.update(pivots=pivots, rets=rets, risk_on=risk_on, max_dd_ok=max_dd_ok)


def objective_dd(m: dict, max_dd_ok: float) -> float:
    """Sharpe, punished hard once the drawdown exceeds what the risk profile allows."""
    return m["sharpe"] - max(0.0, abs(m["max_dd"]) - max_dd_ok) * 10


def _eval_chunk(args):
    cfgs, start, end = args
    out = []
    for cfg in cfgs:
        curve, _ = simulate(_W["pivots"][cfg.hold_days], _W["rets"], cfg, start, end,
                            risk_on=_W["risk_on"])
        m = metrics(curve, cfg.capital)
        out.append((cfg, m, objective_dd(m, _W.get("max_dd_ok", 0.25))))
    return out


def tune(pool, base: SimConfig, horizons, start, end, grid=GRID):
    keys = list(grid)
    cfgs = [replace(base, hold_days=h, **dict(zip(keys, combo)))
            for h in horizons for combo in itertools.product(*grid.values())]
    n = max(1, len(cfgs) // (os.cpu_count() * 2))
    chunks = [(cfgs[i:i + n], start, end) for i in range(0, len(cfgs), n)]
    res = [r for part in pool.map(_eval_chunk, chunks) for r in part]
    res.sort(key=lambda t: t[2], reverse=True)
    return res


# ------------------------------------------------------------- scores ----

def variant_scores(name: str, spec: dict, symbols, horizons, score_start, uni) -> dict:
    kind = spec.get("kind", "class")
    if kind == "rule":
        return {h: rule_scores(spec, symbols, score_start) for h in horizons}
    if kind == "ensemble":
        mem = variant_scores(spec["members"], VARIANTS[spec["members"]], symbols, horizons,
                             score_start, uni)
        ranked = [s.assign(score=s.groupby("date")["score"].rank(pct=True)) for s in mem.values()]
        ens = (pd.concat(ranked).groupby(["date", "symbol"])["score"].mean()
                 .groupby(level="date").rank(pct=True).mul(2).sub(1).reset_index())
        return {h: ens for h in horizons}
    if spec.get("reuse"):
        return variant_scores(spec["reuse"], VARIANTS[spec["reuse"]], symbols, horizons,
                              score_start, uni)
    out = {}
    for h in horizons:
        cache = EXP_DIR / f"scores_{name}_{uni}_h{h}.parquet"
        if cache.exists():
            sc = pd.read_parquet(cache)
            if sc["date"].min() <= score_start:
                out[h] = sc
                continue
        ds = build_dataset.build_dataset(symbols, horizon_days=h, include_cross_sentiment=False,
                                         **spec["ds"])
        fc = build_dataset.feature_columns(ds)
        print(f"  {name} h={h}: {len(ds):,} Zeilen, {len(fc)} Features, walk-forward ...", flush=True)
        sc = walk_forward_scores_v(ds, fc, h, score_start, spec)
        sc.to_parquet(cache, index=False)
        out[h] = sc
    return out


def rule_scores(spec, symbols, start):
    """Non-ML baselines, computed from same-day information only."""
    if spec["rule"] == "spy":
        from src.storage import db
        idx = pd.to_datetime(db.read_prices("SPY").index)
        idx = idx[idx >= start]
        return pd.DataFrame({"date": idx, "symbol": "SPY", "score": 1.0})
    ds = build_dataset.build_dataset(symbols, horizon_days=5, include_cross_sentiment=False,
                                     **spec["ds"])
    ds = ds[pd.to_datetime(ds["date"]) >= start].dropna(subset=["mom_12m_skip1m"])
    sc = ds.groupby("date")["mom_12m_skip1m"].rank(pct=True).mul(2).sub(1)
    return ds[["date", "symbol"]].assign(score=sc.values)


def walk_forward_scores_v(ds, fc, h, start, spec):
    if spec.get("kind", "class") == "class":
        return walk_forward_scores(ds, fc, h, start, params_override=spec.get("params"))
    # ranking variant: same loop, different predictor
    df = ds.sort_values("date").reset_index(drop=True)
    dates = pd.DatetimeIndex(sorted(df["date"].unique()))
    test_dates = dates[dates >= start]
    out = []
    for i in range(0, len(test_dates), 21):
        win = test_dates[i:i + 21]
        cut_idx = dates.get_loc(win[0]) - h
        if cut_idx <= 300:
            continue
        train = df[df["date"] < dates[cut_idx]]
        vs = train["date"].quantile(0.9)
        p = Predictor(feature_cols=fc, horizon_days=h, kind="rank")
        if spec.get("params"):
            p.params = {**Predictor.RANK_PARAMS, **spec["params"]}
        p.train(train[train["date"] < vs], df_val=train[train["date"] >= vs])
        test = df[df["date"].isin(win)]
        out.append(test[["date", "symbol"]].assign(score=p.predict_score(test)))
    return pd.concat(out, ignore_index=True)


def to_pivots(scores_by_h, pit: bool = False):
    out = {}
    for h, s in scores_by_h.items():
        pv = s.pivot(index="date", columns="symbol", values="score")
        if pit:   # only stocks that were index members on that day are tradable
            mask = universe.membership_mask(pd.DatetimeIndex(pv.index), list(pv.columns))
            pv = pv.where(mask.values)
        out[h] = pv
    return out


# ---------------------------------------------------------------- WFO ----

def wfo(pool, pivots, rets, risk_on, base, horizons, blocks, tune_months, grid=GRID):
    equity, curves, chosen, trades = base.capital, [], [], []
    for b_start, b_end in blocks:
        t_start = b_start - pd.DateOffset(months=tune_months)
        best_cfg, best_m, _ = tune(pool, base, horizons, t_start, b_start - pd.Timedelta(days=1),
                                   grid=grid)[0]
        cfg = replace(best_cfg, capital=equity)
        curve, tr = simulate(pivots[cfg.hold_days], rets, cfg, b_start, b_end, risk_on=risk_on)
        if curve.empty:
            continue
        equity = float(curve.iloc[-1])
        curves.append(curve)
        trades.append(tr.assign(block=str(b_start.date())))
        chosen.append({"block": f"{b_start.date()}..{b_end.date()}",
                       **{k: v for k, v in asdict(best_cfg).items()
                          if k in ("hold_days", *GRID.keys())},
                       "tune_sharpe": round(best_m["sharpe"], 2),
                       "block_return": round(float(curve.iloc[-1] / curve.iloc[0] - 1), 4)})
    curve = pd.concat(curves)
    curve = curve[~curve.index.duplicated(keep="last")]
    return curve, pd.DataFrame(chosen), pd.concat(trades, ignore_index=True)


def timeline(last, dev_months, vault_months, block_months, tune_months):
    vault_start = last - pd.DateOffset(months=vault_months)
    dev_start = vault_start - pd.DateOffset(months=dev_months)
    oos_start = dev_start + pd.DateOffset(months=tune_months)
    blocks, s = [], oos_start
    while s < vault_start:
        e = min(s + pd.DateOffset(months=block_months), vault_start) - pd.Timedelta(days=1)
        blocks.append((s, e))
        s = e + pd.Timedelta(days=1)
    return dev_start, oos_start, vault_start, blocks


# --------------------------------------------------------------- main ----

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="R4,R5,R6,R7,R8")
    ap.add_argument("--finalize", default=None, help="variant to vault-test and deploy")
    ap.add_argument("--universe", choices=["etfs", "sp500", "all", "pit"], default="etfs",
                    help="pit = single stocks, point-in-time S&P 500 membership")
    ap.add_argument("--risk", choices=["normal", "aggressive"], default="normal",
                    help="max drawdown tolerated by the tuner: 25 %% or 40 %%")
    ap.add_argument("--horizons", default="5,10,20")
    ap.add_argument("--capital", type=float, default=1000.0)
    ap.add_argument("--max-leverage", type=float, default=5.0)
    ap.add_argument("--dev-months", type=int, default=36)
    ap.add_argument("--vault-months", type=int, default=6)
    ap.add_argument("--block-months", type=int, default=6)
    ap.add_argument("--tune-months", type=int, default=12)
    args = ap.parse_args()

    uni = args.universe
    symbols = {"etfs": universe.etf_symbols, "sp500": universe.symbols,
               "all": universe.all_symbols,
               "pit": lambda: universe.pit_symbols("2021-01-01")}[uni]()
    if uni == "pit":   # keep only tickers we have prices for
        symbols = [t for t in symbols if (config.PRICES_DIR / f"{t}.parquet").exists()]
    max_dd_ok = 0.40 if args.risk == "aggressive" else 0.25
    args.max_dd_ok = max_dd_ok
    if "SPY" not in symbols:
        symbols = symbols + ["SPY"]
    ensure_data(symbols, refresh=False)
    rets = daily_returns_panel(symbols)
    last = rets.index.max()
    dev_start, oos_start, vault_start, blocks = timeline(
        last, args.dev_months, args.vault_months, args.block_months, args.tune_months)
    horizons = [int(h) for h in args.horizons.split(",")]
    risk_on = risk_on_series()
    base = SimConfig(capital=args.capital, max_leverage=args.max_leverage)
    print(f"Dev {dev_start.date()}..{vault_start.date()} (OOS ab {oos_start.date()}, "
          f"{len(blocks)} Blöcke) | Tresor {vault_start.date()}..{last.date()}", flush=True)

    if args.finalize:
        return finalize(args, VARIANTS[args.finalize], symbols, rets, risk_on, base, horizons,
                        dev_start, vault_start, last, uni)

    board_path = EXP_DIR / "leaderboard.csv"
    board = pd.read_csv(board_path) if board_path.exists() else pd.DataFrame()
    spy = rets["SPY"].loc[oos_start:vault_start - pd.Timedelta(days=1)].fillna(0)
    curves = {"SPY Buy&Hold 1x": args.capital * (1 + spy).cumprod()}

    for name in args.variants.split(","):
        spec = VARIANTS[name]
        print(f"\n=== {name}: {spec['desc']}", flush=True)
        sc = variant_scores(name, spec, symbols, horizons, dev_start - pd.Timedelta(days=30), uni)
        pivots = to_pivots(sc, pit=(uni == "pit"))
        grid = {"spy": GRID_SPY, "robust": GRID_ROBUST, "aggr": GRID_AGGR}.get(spec.get("grid"), GRID)
        with ProcessPoolExecutor(initializer=_init_worker, initargs=(pivots, rets, risk_on, max_dd_ok)) as pool:
            curve, chosen, trades = wfo(pool, pivots, rets, risk_on, base, horizons, blocks,
                                        args.tune_months, grid=grid)
        m = metrics(curve, args.capital)
        r = curve.pct_change().dropna()
        yrs = len(r) / 252
        row = {"variant": name, "universe": uni, "risk": args.risk, "desc": spec["desc"],
               "run_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
               "oos_period": f"{oos_start.date()}..{vault_start.date()}",
               "final_eur": m["final_eur"], "oos_return": round(m["return"], 4),
               "cagr": round((1 + m["return"]) ** (1 / yrs) - 1, 4) if yrs > 0 else 0,
               "max_dd": round(m["max_dd"], 4), "sharpe": round(m["sharpe"], 2),
               "calmar": round(m["calmar"], 2),
               "avg_gross_lev": round(float(trades.loc[trades.event == "REBALANCE", "gross_leverage"].mean()), 2),
               "stops": int((trades.event == "STOP").sum()),
               "margin_calls": int((trades.event == "MARGIN CALL").sum())}
        print(pd.Series(row).to_string(), flush=True)
        print(chosen.to_string(index=False), flush=True)
        if not board.empty:
            board = board[~((board.variant == name) & (board.universe == uni))]
        board = pd.concat([board, pd.DataFrame([row])], ignore_index=True)
        board.to_csv(board_path, index=False)
        chosen.to_csv(EXP_DIR / f"chosen_{name}_{uni}.csv", index=False)
        trades.to_csv(EXP_DIR / f"trades_{name}_{uni}.csv", index=False)
        curve.to_frame("equity").to_csv(EXP_DIR / f"curve_{name}_{uni}.csv")

    # report with every curve on the leaderboard for this universe
    for _, row in board[board.universe == uni].iterrows():
        f = EXP_DIR / f"curve_{row.variant}_{uni}.csv"
        if f.exists():
            curves[f"{row.variant} ({row.desc})"] = pd.read_csv(f, index_col=0, parse_dates=True)["equity"]
    m_spy = metrics(curves["SPY Buy&Hold 1x"], args.capital)
    write_board_report(board[board.universe == uni], curves, m_spy, args, oos_start, vault_start)


def write_board_report(board, curves, m_spy, args, oos_start, vault_start):
    import plotly.graph_objects as go
    fig = go.Figure()
    for name, c in curves.items():
        fig.add_trace(go.Scatter(x=c.index, y=c.values, name=name, mode="lines",
                                 line=dict(dash="dot" if name.startswith("SPY") else "solid")))
    fig.update_layout(title="Out-of-Sample-Kontostand je Modell-Variante (walk-forward, EUR)",
                      template="plotly_white", height=560, yaxis_title="EUR",
                      legend=dict(orientation="h", y=-0.2))
    b = board.sort_values("sharpe", ascending=False).copy()
    for c in ("oos_return", "cagr", "max_dd"):
        b[c] = (b[c] * 100).map("{:+.1f} %".format)
    spy_txt = (f"SPY im selben Zeitraum: {m_spy['return']*100:+.1f} %, max. Drawdown "
               f"{m_spy['max_dd']*100:.1f} %, Sharpe {m_spy['sharpe']:.2f}")
    chosen_html = ""
    for v in board.variant:
        f = EXP_DIR / f"chosen_{v}_{args.universe}.csv"
        if f.exists():
            chosen_html += f"<h3>{v}</h3>" + pd.read_csv(f).to_html(index=False)
    html = f"""<!DOCTYPE html><html lang="de"><head><meta charset="utf-8"><title>Modell-Runden</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1200px;margin:2rem auto;padding:0 1rem;color:#222}}
table{{border-collapse:collapse;font-size:.85rem;margin:.6rem 0}}td,th{{border:1px solid #ddd;padding:4px 8px;text-align:right}}
th{{background:#f4f4f4}}.note{{background:#eef4ff;border-left:4px solid #4a7bd0;padding:.6rem 1rem}}</style></head><body>
<h1>Modell-Verbesserungsrunden ({args.universe}, {args.capital:.0f} €, max {args.max_leverage:.0f}x)</h1>
<div class="note">Out-of-Sample {oos_start.date()} bis {vault_start.date()}: Die Handelsparameter werden alle
{args.block_months} Monate nur auf den {args.tune_months} Monaten davor justiert und dann blind angewendet.
Die letzten {args.vault_months} Monate (Tresor) sind hier nicht enthalten.<br>{spy_txt}</div>
{fig.to_html(full_html=False, include_plotlyjs="cdn")}
<h2>Rangliste (nach Sharpe)</h2>{b.to_html(index=False)}
<h2>Gewählte Parameter pro Block</h2>{chosen_html}
</body></html>"""
    out = EXP_DIR / f"report_{args.universe}.html"
    out.write_text(html, encoding="utf-8")
    print(f"\nReport: {out}")


def finalize(args, spec, symbols, rets, risk_on, base, horizons, dev_start, vault_start, last, uni):
    name = args.finalize
    sc = variant_scores(name, spec, symbols, horizons, dev_start - pd.Timedelta(days=30), uni)
    pivots = to_pivots(sc, pit=(uni == "pit"))
    grid = {"spy": GRID_SPY, "robust": GRID_ROBUST, "aggr": GRID_AGGR}.get(spec.get("grid"), GRID)
    with ProcessPoolExecutor(initializer=_init_worker, initargs=(pivots, rets, risk_on, args.max_dd_ok)) as pool:
        # 1) vault test: tune on 12 months before the vault, run vault once
        t0 = vault_start - pd.DateOffset(months=args.tune_months)
        cfg_v, m_t, _ = tune(pool, base, horizons, t0, vault_start - pd.Timedelta(days=1), grid=grid)[0]
        curve, trades = simulate(pivots[cfg_v.hold_days], rets, cfg_v, vault_start, last, risk_on=risk_on)
        m_v = metrics(curve, base.capital)
        spy = rets["SPY"].loc[vault_start:last].fillna(0)
        m_spy = metrics(base.capital * (1 + spy).cumprod(), base.capital)
        # 2) production settings: tune on the most recent 12 months
        t1 = last - pd.DateOffset(months=args.tune_months)
        cfg_p, m_p, _ = tune(pool, base, horizons, t1, last, grid=grid)[0]
    vault = {"variant": name, "vault": f"{vault_start.date()}..{last.date()}",
             "vault_cfg": asdict(cfg_v), "vault_result": m_v, "spy_vault": m_spy}
    (EXP_DIR / f"vault_{name}_{uni}.json").write_text(json.dumps(vault, indent=2, default=str))
    trades.to_csv(EXP_DIR / f"vault_trades_{name}_{uni}.csv", index=False)
    curve.to_frame("equity").to_csv(EXP_DIR / f"vault_curve_{name}_{uni}.csv")
    print("\nTRESOR-TEST:", json.dumps({k: vault[k] for k in ("vault_result", "spy_vault")}, indent=2))

    # 3) production model on all labelled data with the chosen horizon
    h = cfg_p.hold_days
    ds = build_dataset.build_dataset(symbols, horizon_days=h, include_cross_sentiment=False, **spec["ds"])
    fc = build_dataset.feature_columns(ds)
    lab = ds.dropna(subset=["fwd_return"])
    vs = lab["date"].quantile(0.95)
    p = Predictor(feature_cols=fc, horizon_days=h, kind=spec.get("kind", "class"))
    if spec.get("params"):
        p.params = ({**Predictor.RANK_PARAMS, **spec["params"]} if p.kind == "rank"
                    else {**p.params, **spec["params"]})
    p.train(lab[lab["date"] < vs], df_val=lab[lab["date"] >= vs])
    p.save("predictor")
    strategy = {**asdict(cfg_p), "capital": args.capital, "universe": uni, "variant": name,
                "variant_desc": spec["desc"], "dataset_kwargs": spec["ds"],
                "include_cross_sentiment": False, "model_kind": spec.get("kind", "class"), "risk": args.risk, "rule": spec.get("rule"),
                "tuned_on": f"{t1.date()}..{last.date()}", "tuned_at": datetime.now().isoformat(),
                "vault_return": m_v["return"], "vault_spy_return": m_spy["return"]}
    (config.CONFIG_DIR / "strategy.json").write_text(json.dumps(strategy, indent=2))
    print("\nProduktiv-Strategie:", json.dumps(strategy, indent=2))


if __name__ == "__main__":
    main()
