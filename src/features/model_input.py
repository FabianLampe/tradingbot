"""Puts prices, news, filings and the influence network into one table.

`build()` recomputes everything from the raw files in one go. The backtest and
the live bot call the same function, so a feature cannot mean one thing in the
test and another in production.
"""
from __future__ import annotations

import time
from collections import UserDict
from collections.abc import Container, MutableMapping
from dataclasses import dataclass

import numpy as np

from src import machine
from src.features import fundamental_features, influence, insider_features, news_features as nf, panel, short_features
from src.features.panel import Market

HORIZONS = (5, 10, 20)
PEERS = ("res_1", "res_5", "res_21", "res_mom_12_1", "ear_fresh", "tone_5", "tone_change", "news_n_5",
         "news_alpha_5", "news_alpha_20", "analyst_net")         # what a company learns about its neighbours


class Compact(UserDict):
    """The features the bot looks at in a sixth of the memory. Only those in `read` are kept, and of these only
    the values of tradable companies and of the last day: nothing else is looked at before the next opening.
    Reading a feature gives the full table again, with gaps. `whole`: kept without gaps until release()."""

    def __init__(self, ok: np.ndarray, read: Container[str], whole: tuple[str, ...] = ()):
        super().__init__()
        self.look, self.read, self.whole = ok.copy(), read, set(whole)
        self.look[-1] = True

    def __setitem__(self, name: str, v: np.ndarray) -> None:
        if name in self.whole:
            self.data[name] = v
        elif name in self.read:
            self.data[name] = v[self.look]

    def __getitem__(self, name: str) -> np.ndarray:
        v = self.data[name]
        if v.ndim == 2:
            return v
        out = np.full(self.look.shape, np.nan, v.dtype)
        out[self.look] = v
        return out

    def release(self) -> None:
        names, self.whole = self.whole & set(self.data), set()
        for k in names:
            self[k] = self.data.pop(k)


@dataclass
class Inputs:
    m: Market
    ok: np.ndarray                      # tradable companies per decision day
    beta: np.ndarray                    # market beta known on the decision day
    ivol: np.ndarray                    # daily company-specific volatility
    res: np.ndarray                     # company-specific returns, row = day of the close
    feats: MutableMapping[str, np.ndarray]     # raw features [day, company]
    group: dict[str, str]               # feature -> price | news | fund | graph
    y: dict[int, np.ndarray]            # targets in sigmas per horizon
    graph: influence.Graph
    graphs: dict[str, influence.Graph]
    news: object = None                 # headlines of the last days with decision day attached


def build(until=None, verbose: bool = False, horizons=HORIZONS, read: Container[str] | None = None) -> Inputs:
    """`read`: the features the bot looks at. They are kept as `Compact`: the same numbers in less memory."""
    clock = time.time()

    def log(msg: str) -> None:
        nonlocal clock
        machine.free_memory()
        if verbose:
            print(f"  {msg:<34s} {time.time() - clock:5.1f}s", flush=True)
        clock = time.time()

    m = panel.load_market(until)
    ok = panel.tradable(m)
    res, beta = panel.residual_returns(m)
    log("Kurse, Restrenditen")
    feats = {} if read is None else Compact(ok, read, ("beta", "ivol_63", *PEERS, "peer_res_5", "peer_ret_21", "shares_out"))
    group: dict[str, str] = {}

    def label(kind: str) -> None:
        group.update({k: kind for k in feats if k not in group})

    panel.price_features(m, res, beta, feats)
    label("price")
    beta_l, ivol_l = feats["beta"], np.maximum(feats["ivol_63"], 0.004)
    log("Kursmerkmale")

    y = {}
    for h in horizons:
        e = panel.neutral(panel.forward_returns(m, h), beta_l, m.sector, ok)
        y[h] = np.clip(e / (ivol_l * np.sqrt(h)), -4, 4)
    log("Zielgrößen")

    rows = nf.company_news(m)
    nd = nf.aggregate(m, rows)
    together = rows[["key", "t", "j", "n_tags"]]                      # all the network needs to know
    rows = rows[rows["t"] >= len(m.days) - nf.RECENT]
    log("Schlagzeilen zusammengefasst")
    for h in (5, 20):
        feats[f"news_alpha_{h}"] = nf.spread_alpha(m, nd, nf.news_alpha(m, nd, y[h], h), 2.0 if h == 5 else 6.0,
                                                   10 if h == 5 else 30)
    nd.emb = None                                                     # 1.5 GB nobody needs from here on
    log("Gelernte News-Wirkung")
    nf.news_features(m, nd, feats)
    ff, earn = nf.filing_features(m, res)
    feats.update(ff)
    feats.update(nf.news_split_returns(m, res, nd, earn))
    feats.update(insider_features.insider_features(m))
    del nd, ff, earn
    label("news")
    log("News- und Meldungsmerkmale")
    fundamental_features.fundamental_features(m, ok, out=feats)
    label("fund")
    log("Bilanzmerkmale")
    short_features.short_features(m, feats["shares_out"], feats)
    label("short")
    log("Leerverkäufe")

    graphs = {"returns": influence.return_graph(m, beta), "news": influence.news_graph(m, together),
              "industry": influence.industry_graph(m)}
    del together
    mix = influence.blend(list(graphs.values()), [0.5, 0.25, 0.25])
    log("Einflussnetz")
    for name in PEERS:
        feats[f"peer_{name}"] = influence.propagate(mix, feats[name])
    for name in ("res_21", "ear_fresh"):
        for g in ("returns", "news", "industry"):
            feats[f"peer_{g}_{name}"] = influence.propagate(graphs[g], feats[name])
    r21 = panel.lag(panel.roll_sum(panel.daily_returns(m), 21, 12))
    feats["peer_ret_21"] = influence.propagate(mix, r21)
    feats["gap_5"] = feats["peer_res_5"] - feats["res_5"]
    feats["gap_21"] = feats["peer_ret_21"] - r21
    label("graph")
    if read is not None:
        feats.release()
    log("Merkmale der Nachbarn")
    return Inputs(m=m, ok=ok, beta=beta_l, ivol=ivol_l, res=res, feats=feats, group=group, y=y,
                  graph=mix, graphs=graphs, news=rows)
