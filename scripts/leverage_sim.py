"""Leveraged paper-trading simulation with iterative tuning.

    python scripts/leverage_sim.py --capital 1000 --max-leverage 5 --months 12

What it does
------------
1. Builds the supervised dataset for the universe (default: ETFs).
2. Walk-forward predictions over the last `--months` months: the model is
   retrained every ~21 trading days on data strictly before the window,
   with an embargo of `horizon` days so no training label overlaps the
   test window.
3. Simulates a margin account day by day (mark-to-market):
     - start capital in EUR, gross leverage capped at --max-leverage
     - leverage sized by a volatility target and signal strength
     - transaction costs on turnover, financing cost on borrowed money
     - stop-loss per holding period, margin call -> account wiped
4. Tuning in rounds: the parameter grid is scored on the TUNE period
   (first half of the window) only; the best settings are then run once on
   the HOLDOUT period (second half), which the tuner never saw.
   Round 2 refines the grid around round 1's best settings.

Outputs go to data/journal/leverage_runs/<timestamp>/:
    results.md, report.html, grid_round*.csv, best_config.json, equity_*.csv

Returns are computed on USD prices; the EUR/USD effect is ignored.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

import config
from src.data import macro, prices, universe
from src.features import build_dataset
from src.model.predictor import Predictor

TRADING_DAYS = 252


# --------------------------------------------------------------- data ----

def ensure_data(symbols: list[str], refresh: bool) -> None:
    missing = [s for s in symbols if not (config.PRICES_DIR / f"{s}.parquet").exists()]
    if missing or refresh:
        prices.download_and_cache(symbols if refresh else missing)
    macro_path = config.MACRO_DIR / "fred_panel.parquet"
    if refresh or not macro_path.exists():
        df = macro.fetch_panel(start="2008-01-01")
        if not df.empty:
            df.to_parquet(macro_path)


def daily_returns_panel(symbols: list[str]) -> pd.DataFrame:
    from src.features import returns as ret
    closes = ret.build_close_panel(symbols)
    return closes.pct_change()


# ------------------------------------------------------- predictions ----

def walk_forward_scores(
    dataset: pd.DataFrame,
    feature_cols: list[str],
    horizon: int,
    test_start: pd.Timestamp,
    retrain_every: int = 21,
    params_override: dict | None = None,
) -> pd.DataFrame:
    """Out-of-sample score for every (date, symbol) from test_start on."""
    df = dataset.sort_values("date").reset_index(drop=True)
    dates = pd.DatetimeIndex(sorted(df["date"].unique()))
    test_dates = dates[dates >= test_start]
    out = []
    for i in range(0, len(test_dates), retrain_every):
        win = test_dates[i:i + retrain_every]
        # embargo: the last training label must end before the window starts
        cut_idx = dates.get_loc(win[0]) - horizon
        if cut_idx <= 300:
            continue
        cutoff = dates[cut_idx]
        train = df[df["date"] < cutoff]
        val_split = train["date"].quantile(0.9)
        p = Predictor(feature_cols=feature_cols, horizon_days=horizon)
        if params_override:
            p.params.update(params_override)
        p.train(train[train["date"] < val_split], df_val=train[train["date"] >= val_split])
        test = df[df["date"].isin(win)]
        out.append(test[["date", "symbol"]].assign(score=p.predict_score(test)))
    return pd.concat(out, ignore_index=True)


# -------------------------------------------------------- simulation ----

@dataclass(frozen=True)
class SimConfig:
    capital: float = 1000.0
    max_leverage: float = 5.0
    hold_days: int = 5              # rebalance interval
    top_n: int = 3
    min_score: float = 0.05         # signal threshold; below -> no position
    allow_short: bool = False
    target_vol: float = 0.30        # annualised portfolio vol target
    stop_loss: float = 0.08         # max loss on equity per holding period
    cost_bps: float = 5.0           # per side, on traded notional
    financing_rate: float = 0.06    # p.a. on borrowed notional (gross > 1)
    short_borrow_rate: float = 0.01 # p.a. extra on short notional
    margin_call: float = 0.2        # wiped if equity < 20 % of start capital
    regime: str = "off"             # off | cash | cap1: when SPY < 200d SMA go flat / max 1x


def risk_on_series(symbol: str = "SPY", window: int = 200) -> pd.Series:
    """True on days the benchmark closes above its `window`-day SMA."""
    from src.storage import db
    px = db.read_prices(symbol)["adj_close"]
    px.index = pd.to_datetime(px.index)
    return px > px.rolling(window).mean()


def simulate(scores: pd.DataFrame, rets: pd.DataFrame, cfg: SimConfig,
             start: pd.Timestamp, end: pd.Timestamp,
             risk_on: pd.Series | None = None) -> tuple[pd.Series, pd.DataFrame]:
    """Daily mark-to-market of a leveraged long(/short) book.
    `scores` is either long format (date, symbol, score) or an already
    pivoted date x symbol frame."""
    pivot = (scores if "score" not in scores.columns
             else scores.pivot(index="date", columns="symbol", values="score"))
    if cfg.regime != "off" and risk_on is None:
        risk_on = risk_on_series()
    days = rets.index[(rets.index >= start) & (rets.index <= end)]
    days = days[days.isin(pivot.index)]
    equity = cfg.capital
    curve, trades = {}, []
    weights = pd.Series(dtype=float)        # signed exposure / equity
    period_start_eq, stopped, wiped = equity, False, False
    vol_lookback = 60

    for k, d in enumerate(days):
        # 1) P&L of the book held overnight into day d
        if not weights.empty and not wiped:
            r = rets.loc[d, weights.index].fillna(0.0)
            gross = weights.abs().sum()
            pnl = float((weights * r).sum())
            fin = max(gross - 1.0, 0.0) * cfg.financing_rate / TRADING_DAYS
            fin += weights[weights < 0].abs().sum() * cfg.short_borrow_rate / TRADING_DAYS
            equity *= (1 + pnl - fin)
            # weights drift with prices
            weights = weights * (1 + r) / (1 + pnl) if (1 + pnl) > 0 else weights * 0
            if equity < cfg.capital * cfg.margin_call:
                wiped = True
                trades.append({"date": d, "event": "MARGIN CALL", "equity": equity})
                weights = pd.Series(dtype=float)
            elif equity < period_start_eq * (1 - cfg.stop_loss) and not stopped:
                cost = weights.abs().sum() * cfg.cost_bps / 1e4
                equity *= (1 - cost)
                trades.append({"date": d, "event": "STOP", "equity": equity})
                weights, stopped = pd.Series(dtype=float), True
        curve[d] = equity
        if wiped:
            continue

        # 2) rebalance
        if k % cfg.hold_days != 0:
            continue
        s = pivot.loc[d].dropna()
        longs = s[s >= cfg.min_score].nlargest(cfg.top_n)
        shorts = s[s <= -cfg.min_score].nsmallest(cfg.top_n) if cfg.allow_short else s.iloc[0:0]
        new_w = pd.Series(dtype=float)
        off = cfg.regime != "off" and not bool(risk_on.get(d, True))
        if off and cfg.regime == "cash":
            longs, shorts = longs.iloc[0:0], shorts.iloc[0:0]
        if len(longs) + len(shorts):
            raw = pd.concat([longs, shorts])
            if raw.abs().sum() == 0:
                raw = raw * 0 + np.sign(raw).replace(0, 1)
            base = raw / raw.abs().sum()            # score-weighted, gross 1
            hist = rets.loc[:d, base.index].tail(vol_lookback).fillna(0.0)
            port_vol = float((hist @ base).std() * np.sqrt(TRADING_DAYS))
            lev = cfg.target_vol / port_vol if port_vol > 0 else 1.0
            lev = float(np.clip(lev, 0.0, cfg.max_leverage))
            if off:                                  # regime "cap1"
                lev = min(lev, 1.0)
            new_w = base * lev
        turnover = new_w.sub(weights, fill_value=0.0).abs().sum()
        equity *= (1 - turnover * cfg.cost_bps / 1e4)
        curve[d] = equity
        weights, period_start_eq, stopped = new_w, equity, False
        trades.append({
            "date": d, "event": "REBALANCE", "equity": round(equity, 2),
            "gross_leverage": round(float(new_w.abs().sum()), 2),
            "positions": ", ".join(f"{sym} {w:+.2f}x" for sym, w in new_w.items()) or "cash",
        })
    return pd.Series(curve, name="equity"), pd.DataFrame(trades)


def metrics(curve: pd.Series, capital: float) -> dict:
    if curve.empty:
        return {"final_eur": capital, "return": 0.0, "max_dd": 0.0, "sharpe": 0.0, "calmar": 0.0}
    r = curve.pct_change().dropna()
    dd = float((curve / curve.cummax() - 1).min())
    ret = float(curve.iloc[-1] / capital - 1)
    sharpe = float(np.sqrt(TRADING_DAYS) * r.mean() / r.std()) if r.std() > 0 else 0.0
    return {
        "final_eur": round(float(curve.iloc[-1]), 2),
        "return": ret,
        "max_dd": dd,
        "sharpe": sharpe,
        "calmar": ret / abs(dd) if dd < 0 else ret,
    }


def objective(m: dict) -> float:
    """Risk-adjusted score used for tuning: Sharpe, punished hard for deep
    drawdowns (with 5x leverage, survival matters more than peak return)."""
    penalty = max(0.0, abs(m["max_dd"]) - 0.25) * 10
    return m["sharpe"] - penalty


# ------------------------------------------------------------- tuning ----

def run_grid(grid: dict, base: SimConfig, scores_by_h: dict, rets, start, end) -> pd.DataFrame:
    keys = list(grid)
    rows = []
    for combo in itertools.product(*grid.values()):
        kw = dict(zip(keys, combo))
        h = kw.pop("horizon")
        cfg = replace(base, hold_days=h, **kw)
        curve, _ = simulate(scores_by_h[h], rets, cfg, start, end)
        m = metrics(curve, cfg.capital)
        rows.append({"horizon": h, **kw, **m, "objective": objective(m)})
    return pd.DataFrame(rows).sort_values("objective", ascending=False).reset_index(drop=True)


def _neighbours(values: list, best, numeric: bool):
    if not numeric:
        return [best]
    vals = sorted(set(values))
    i = vals.index(best)
    lo = vals[max(i - 1, 0)]
    hi = vals[min(i + 1, len(vals) - 1)]
    cand = {best, (lo + best) / 2, (hi + best) / 2}
    if isinstance(best, int) and not isinstance(best, bool):
        cand = {int(round(c)) for c in cand}
    return sorted(cand)


def row_to_cfg(row: pd.Series, base: SimConfig) -> SimConfig:
    fields = {f for f in asdict(base)}
    kw = {k: (v.item() if hasattr(v, "item") else v) for k, v in row.items() if k in fields}
    return replace(base, hold_days=int(row["horizon"]), **kw)


# --------------------------------------------------------------- main ----

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", choices=["etfs", "sp500", "all"], default="etfs")
    ap.add_argument("--capital", type=float, default=1000.0)
    ap.add_argument("--max-leverage", type=float, default=5.0)
    ap.add_argument("--months", type=int, default=12)
    ap.add_argument("--horizons", default="5,10")
    ap.add_argument("--refresh", action="store_true", help="re-download all prices")
    ap.add_argument("--model", choices=["v1", "v2"], default="v2",
                    help="v1: absolute label; v2: relative label + cross-sectional features")
    args = ap.parse_args()

    symbols = {"etfs": universe.etf_symbols, "sp500": universe.symbols,
               "all": universe.all_symbols}[args.universe]()
    ensure_data(symbols + ["SPY"], args.refresh)
    rets = daily_returns_panel(symbols)
    last = rets.index.max()
    test_start = last - pd.DateOffset(months=args.months)
    split = test_start + (last - test_start) / 2
    print(f"Fenster: {test_start.date()} .. {last.date()}  | Tuning bis {split.date()}, Holdout danach")

    horizons = [int(h) for h in args.horizons.split(",")]
    scores_by_h, model_meta = {}, {}
    for h in horizons:
        v2 = args.model == "v2"
        ds = build_dataset.build_dataset(symbols, horizon_days=h, include_cross_sentiment=False,
                                         cross_sectional=v2, relative_label=v2)
        fc = build_dataset.feature_columns(ds)
        print(f"Horizont {h}d: {len(ds):,} Zeilen, {len(fc)} Features -> walk-forward ...")
        scores_by_h[h] = walk_forward_scores(ds, fc, h, test_start - pd.Timedelta(days=90))
        model_meta[h] = (ds, fc)

    base = SimConfig(capital=args.capital, max_leverage=args.max_leverage)
    tune_start = test_start
    run_dir = config.JOURNAL_DIR / "leverage_runs" / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)

    # ---- round 1: coarse grid on TUNE period
    grid1 = {
        "horizon": horizons,
        "top_n": [1, 2, 3, 5],
        "min_score": [0.0, 0.05, 0.10, 0.20],
        "target_vol": [0.15, 0.25, 0.40, 0.60],
        "stop_loss": [0.05, 0.10, 1.0],
        "allow_short": [False, True],
    }
    g1 = run_grid(grid1, base, scores_by_h, rets, tune_start, split)
    g1.to_csv(run_dir / "grid_round1.csv", index=False)
    best1 = g1.iloc[0]
    print("\nRunde 1 – beste Tuning-Einstellung:\n", best1.to_string())

    # ---- round 2: refine numerics around round-1 best
    grid2 = {"horizon": [int(best1["horizon"])]}
    for k, vals in grid1.items():
        if k == "horizon":
            continue
        numeric = not isinstance(vals[0], bool)
        grid2[k] = _neighbours(vals, best1[k].item() if hasattr(best1[k], "item") else best1[k], numeric)
    grid2["max_leverage"] = sorted({1.0, 2.0, 3.0, args.max_leverage})
    g2 = run_grid(grid2, base, scores_by_h, rets, tune_start, split)
    g2.to_csv(run_dir / "grid_round2.csv", index=False)
    best2 = g2.iloc[0]
    print("\nRunde 2 – beste Tuning-Einstellung:\n", best2.to_string())

    # ---- evaluate: baseline (untuned) vs round1 vs round2 on HOLDOUT + full window
    spy = rets["SPY"].loc[test_start:last].fillna(0)
    spy_curve = args.capital * (1 + spy).cumprod()
    variants = {
        "Start (untuned)": replace(base, hold_days=horizons[0]),
        "Runde 1": row_to_cfg(best1, base),
        "Runde 2": row_to_cfg(best2, base),
    }
    if "max_leverage" not in best1:
        variants["Runde 1"] = replace(variants["Runde 1"], max_leverage=args.max_leverage)
    summary, curves, trade_logs = [], {}, {}
    for name, cfg in variants.items():
        for period, (a, b) in {"Tuning": (tune_start, split), "Holdout": (split, last),
                               "Gesamt 12M": (tune_start, last)}.items():
            curve, trades = simulate(scores_by_h[cfg.hold_days], rets, cfg, a, b)
            m = metrics(curve, cfg.capital)
            summary.append({"variante": name, "zeitraum": period, **m})
            if period == "Gesamt 12M":
                curves[name] = curve
                trade_logs[name] = trades
                curve.to_csv(run_dir / f"equity_{name.split()[0].lower()}_{name.split()[-1].strip('()').lower()}.csv")
    curves["SPY Buy&Hold (1x)"] = spy_curve
    for period, (a, b) in {"Tuning": (tune_start, split), "Holdout": (split, last),
                           "Gesamt 12M": (tune_start, last)}.items():
        s = spy.loc[a:b]
        summary.append({"variante": "SPY Buy&Hold (1x)", "zeitraum": period,
                        **metrics(args.capital * (1 + s).cumprod(), args.capital)})
    summ = pd.DataFrame(summary)
    summ.to_csv(run_dir / "summary.csv", index=False)

    final_cfg = variants["Runde 2"]
    (run_dir / "best_config.json").write_text(json.dumps(asdict(final_cfg), indent=2))
    (config.CONFIG_DIR / "strategy.json").write_text(json.dumps(
        {**asdict(final_cfg), "universe": args.universe, "model": args.model, "tuned_at": datetime.now().isoformat(),
         "tuned_on": f"{tune_start.date()}..{split.date()}"}, indent=2))
    trade_logs["Runde 2"].to_csv(run_dir / "trades_round2.csv", index=False)

    # ---- train the production model on all data with the chosen horizon
    ds, fc = model_meta[final_cfg.hold_days]
    labelled = ds.dropna(subset=["fwd_return"])
    vs = labelled["date"].quantile(0.95)
    prod = Predictor(feature_cols=fc, horizon_days=final_cfg.hold_days)
    prod.train(labelled[labelled["date"] < vs], df_val=labelled[labelled["date"] >= vs])
    prod.save("predictor")

    write_report(run_dir, summ, curves, trade_logs["Runde 2"], g1, g2, final_cfg,
                 (tune_start, split, last), args)
    print(f"\nFertig. Ergebnisse: {run_dir}")


def write_report(run_dir, summ, curves, trades, g1, g2, cfg, period, args):
    import plotly.graph_objects as go
    tune_start, split, last = period
    fig = go.Figure()
    for name, c in curves.items():
        fig.add_trace(go.Scatter(x=c.index, y=c.values, name=name, mode="lines"))
    fig.add_vline(x=split, line_dash="dash", line_color="gray")
    fig.add_annotation(x=split, y=1, yref="paper", text="Tuning | Holdout", showarrow=False)
    fig.update_layout(title=f"Kontostand in EUR (Start {args.capital:.0f} €, max {args.max_leverage:.0f}x Hebel)",
                      yaxis_title="EUR", template="plotly_white", height=500)
    fmt = summ.copy()
    for c in ("return", "max_dd"):
        fmt[c] = (fmt[c] * 100).map("{:+.1f} %".format)
    for c in ("sharpe", "calmar"):
        fmt[c] = fmt[c].map("{:.2f}".format)
    html = f"""<!DOCTYPE html><html lang="de"><head><meta charset="utf-8">
<title>Hebel-Backtest {datetime.now():%d.%m.%Y}</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#222}}
table{{border-collapse:collapse;font-size:.9rem;margin:1rem 0}}td,th{{border:1px solid #ddd;padding:4px 8px;text-align:right}}
th{{background:#f4f4f4}}.warn{{background:#fff4e5;border-left:4px solid #f0a020;padding:.6rem 1rem}}</style></head><body>
<h1>Hebel-Backtest: {args.capital:.0f} € Start, max {args.max_leverage:.0f}x (Modell {args.model})</h1>
<p>Universum: {args.universe}. Zeitraum {tune_start.date()} bis {last.date()}.
Parameter wurden nur auf {tune_start.date()} bis {split.date()} optimiert, danach blind getestet (Holdout).</p>
<div class="warn">Simulation, keine Garantie. Ergebnisse aus wenigen Monaten sind statistisch dünn;
mit Hebel können reale Verluste schnell das ganze Konto kosten.</div>
{fig.to_html(full_html=False, include_plotlyjs="cdn")}
<h2>Ergebnisse</h2>{fmt.to_html(index=False)}
<h2>Gewählte Einstellungen (Runde 2)</h2><pre>{json.dumps(asdict(cfg), indent=2)}</pre>
<h2>Top 10 Tuning-Kombinationen Runde 1</h2>{g1.head(10).round(3).to_html(index=False)}
<h2>Top 10 Tuning-Kombinationen Runde 2</h2>{g2.head(10).round(3).to_html(index=False)}
<h2>Trade-Log (Runde 2, letzte 40 Einträge)</h2>{trades.tail(40).to_html(index=False)}
</body></html>"""
    (run_dir / "report.html").write_text(html, encoding="utf-8")
    md = ["# Hebel-Backtest", "", f"Start {args.capital:.0f} €, max {args.max_leverage:.0f}x, "
          f"{tune_start.date()}..{last.date()} (Tuning bis {split.date()})", "",
          summ.to_markdown(index=False, floatfmt=".3f") if _has_tabulate() else summ.to_string(index=False),
          "", "Gewählte Einstellungen:", "```json", json.dumps(asdict(cfg), indent=2), "```"]
    (run_dir / "results.md").write_text("\n".join(md), encoding="utf-8")


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    main()
