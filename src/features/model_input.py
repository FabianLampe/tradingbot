"""Puts prices, news, filings and the influence network into one table.

`build()` recomputes everything from the raw files in one go. The backtest and
the live bot call the same function, so a feature cannot mean one thing in the
test and another in production.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from src.features import fundamental_features, influence, insider_features, news_features as nf, panel
from src.features.panel import Market

HORIZONS = (5, 10, 20)


@dataclass
class Inputs:
    m: Market
    ok: np.ndarray                      # tradable companies per decision day
    beta: np.ndarray                    # market beta known on the decision day
    ivol: np.ndarray                    # daily company-specific volatility
    res: np.ndarray                     # company-specific returns, row = day of the close
    feats: dict[str, np.ndarray]        # raw features [day, company]
    group: dict[str, str]               # feature -> price | news | fund | graph
    y: dict[int, np.ndarray]            # targets in sigmas per horizon
    fwd: dict[int, np.ndarray]          # raw forward returns per horizon
    graph: influence.Graph
    graphs: dict[str, influence.Graph]
    news: object = None                 # headline rows with decision day attached
    nd: nf.NewsDays | None = None
    alpha_day: dict[int, np.ndarray] = field(default_factory=dict)


def build(until=None, verbose: bool = False, horizons=HORIZONS) -> Inputs:
    clock = time.time()

    def log(msg: str) -> None:
        nonlocal clock
        if verbose:
            print(f"  {msg:<34s} {time.time() - clock:5.1f}s", flush=True)
        clock = time.time()

    m = panel.load_market(until)
    ok = panel.tradable(m)
    res, beta = panel.residual_returns(m)
    log("Kurse, Restrenditen")
    feats = panel.price_features(m, res, beta)
    group = {k: "price" for k in feats}
    beta_l, ivol_l = feats["beta"], np.maximum(feats["ivol_63"], 0.004)
    log("Kursmerkmale")

    fwd, y = {}, {}
    for h in horizons:
        fwd[h] = panel.forward_returns(m, h)
        e = panel.neutral(fwd[h], beta_l, m.sector, ok)
        y[h] = np.clip(e / (ivol_l * np.sqrt(h)), -4, 4)
    log("Zielgrößen")

    rows = nf.company_news(m)
    nd = nf.aggregate(m, rows)
    log("Schlagzeilen zusammengefasst")
    ff, earn = nf.filing_features(m, res)
    nfe = nf.news_features(m, nd)
    split = nf.news_split_returns(m, res, nd, earn)
    for d in (nfe, ff, split, insider_features.insider_features(m)):
        feats.update(d)
        group.update({k: "news" for k in d})
    log("News- und Meldungsmerkmale")
    fund = fundamental_features.fundamental_features(m, ok)
    feats.update(fund)
    group.update({k: "fund" for k in fund})
    log("Bilanzmerkmale")

    alpha_day = {}
    for h in (5, 20):
        alpha_day[h] = nf.news_alpha(m, nd, y[h], h)
        feats[f"news_alpha_{h}"] = nf.spread_alpha(m, nd, alpha_day[h], 2.0 if h == 5 else 6.0,
                                                   10 if h == 5 else 30)
        group[f"news_alpha_{h}"] = "news"
    log("Gelernte News-Wirkung")

    graphs = {"returns": influence.return_graph(m, beta), "news": influence.news_graph(m, rows),
              "industry": influence.industry_graph(m)}
    mix = influence.blend(list(graphs.values()), [0.5, 0.25, 0.25])
    log("Einflussnetz")
    for name in ("res_1", "res_5", "res_21", "res_mom_12_1", "ear_fresh", "tone_5", "tone_change",
                 "news_n_5", "news_alpha_5", "news_alpha_20", "analyst_net"):
        feats[f"peer_{name}"] = influence.propagate(mix, feats[name])
        group[f"peer_{name}"] = "graph"
    for name in ("res_21", "ear_fresh"):
        for g in ("returns", "news", "industry"):
            feats[f"peer_{g}_{name}"] = influence.propagate(graphs[g], feats[name])
            group[f"peer_{g}_{name}"] = "graph"
    r21 = panel.lag(panel.roll_sum(panel.daily_returns(m), 21, 12))
    feats["peer_ret_21"] = influence.propagate(mix, r21)
    feats["gap_5"] = feats["peer_res_5"] - feats["res_5"]
    feats["gap_21"] = feats["peer_ret_21"] - r21
    group.update({"peer_ret_21": "graph", "gap_5": "graph", "gap_21": "graph"})
    log("Merkmale der Nachbarn")
    return Inputs(m=m, ok=ok, beta=beta_l, ivol=ivol_l, res=res, feats=feats, group=group, y=y,
                  fwd=fwd, graph=mix, graphs=graphs, news=rows, nd=nd, alpha_day=alpha_day)
