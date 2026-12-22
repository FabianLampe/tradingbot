"""VERWORFENER VERSUCH, wird von nichts benutzt (Dezember 2026).

Hier lernt das Modell alle Gewichte frei aus den Daten: Ridge-Regression und
Entscheidungsbäume (XGBoost). In den Entwicklungsjahren 2015-2025 war das klar
schlechter als bekannte Signale, die sich bewähren müssen (src/model/ranking.py).
Bei so schwachen Signalen lernt ein freies Modell vor allem Zufall.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.features.model_input import Inputs

BOOST = {"max_depth": 5, "eta": 0.04, "subsample": 0.35, "colsample_bytree": 0.4,
         "colsample_bynode": 0.5, "min_child_weight": 600, "lambda": 60.0, "gamma": 0.0,
         "max_bin": 64, "objective": "reg:squarederror", "tree_method": "hist"}
ROUNDS = 260
HALF_LIFE = 1000.0         # trading days after which a training day counts half
RIDGE_LAMBDA = 2e-3        # relative to the total sample weight


def _device() -> str:
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


@dataclass
class Table:
    """Long format: one row per (decision day, tradable company)."""
    x: np.ndarray            # [rows, features] ranks in [-0.5, 0.5], missing = 0
    t: np.ndarray
    j: np.ndarray
    names: list[str]
    group: dict[str, str]
    shape: tuple[int, int]

    def grid(self, v: np.ndarray) -> np.ndarray:
        out = np.full(self.shape, np.nan, np.float32)
        out[self.t, self.j] = v
        return out

    def columns(self, groups: set[str] | None = None, drop: set[str] = frozenset()) -> np.ndarray:
        return np.array([i for i, n in enumerate(self.names)
                         if (groups is None or self.group[n] in groups) and n not in drop])


def rank_gpu(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Same result as panel.rank_rows, computed on the GPU."""
    import torch
    dev = _device()
    v = torch.from_numpy(np.asarray(x, np.float32)).to(dev)
    ok = torch.from_numpy(mask).to(dev) & torch.isfinite(v)
    v = torch.where(ok, v, torch.full_like(v, float("inf")))
    s, order = v.sort(dim=1)
    n = ok.sum(1, keepdim=True)
    T, N = v.shape
    pos = torch.arange(N, device=dev, dtype=torch.float32).expand(T, N)
    new = torch.ones_like(s, dtype=torch.bool)
    new[:, 1:] = s[:, 1:] != s[:, :-1]
    run = new.long().cumsum(1) - 1
    cnt = torch.zeros_like(s).scatter_add_(1, run, torch.ones_like(s))
    tot = torch.zeros_like(s).scatter_add_(1, run, pos)
    avg = (tot / cnt.clamp_min(1)).gather(1, run)
    r = torch.zeros_like(s).scatter_(1, order, avg)
    out = (r - (n - 1) / 2) / (n - 1).clamp_min(1)
    return torch.where(ok, out, torch.zeros_like(out)).cpu().numpy()


def make_table(inp: Inputs, start: str = "2012-12-31", extra: dict[str, np.ndarray] | None = None,
               extra_group: str = "fund") -> Table:
    feats = dict(inp.feats)
    group = dict(inp.group)
    if extra:
        feats.update(extra)
        group.update({k: extra_group for k in extra})
    first = int(inp.m.days.searchsorted(pd.Timestamp(start)))
    ok = inp.ok.copy()
    ok[:first] = False
    t, j = np.nonzero(ok)
    names = list(feats)
    x = np.empty((len(t), len(names)), np.float32)
    for k, n in enumerate(names):
        x[:, k] = rank_gpu(feats[n], ok)[t, j]
    return Table(x=x, t=t, j=j, names=names, group=group, shape=inp.m.shape)


def day_weights(t: np.ndarray, now: int, half_life: float = HALF_LIFE) -> np.ndarray:
    """Every day counts the same however many companies it has; old days fade."""
    per_day = np.bincount(t)
    return (0.5 ** ((now - t) / half_life) / per_day[t] * 400).astype(np.float32)


# ------------------------------------------------------------- learners ----

def fit_ridge(x: np.ndarray, y: np.ndarray, w: np.ndarray, lam: float = RIDGE_LAMBDA) -> np.ndarray:
    import torch
    dev = _device()
    p = x.shape[1]
    g = torch.zeros((p, p), device=dev, dtype=torch.float64)
    b = torch.zeros(p, device=dev, dtype=torch.float64)
    for a in range(0, len(x), 400_000):
        xs = torch.from_numpy(x[a:a + 400_000]).to(dev).double()
        ws = torch.from_numpy(w[a:a + 400_000]).to(dev).double()
        ys = torch.from_numpy(y[a:a + 400_000]).to(dev).double()
        xw = xs * ws[:, None]
        g += xw.T @ xs
        b += xw.T @ ys
    total = float(w.sum())
    coef = torch.linalg.solve(g + lam * total * torch.eye(p, device=dev, dtype=torch.float64), b)
    return coef.cpu().numpy().astype(np.float32)


def fit_boost(x: np.ndarray, y: np.ndarray, w: np.ndarray, seed: int = 0, rounds: int = ROUNDS,
              params: dict | None = None):
    import xgboost as xgb
    dm = xgb.QuantileDMatrix(x, label=y, weight=w, max_bin=(params or BOOST)["max_bin"])
    return xgb.train({**(params or BOOST), "device": _device(), "seed": seed, "verbosity": 0},
                     dm, num_boost_round=rounds)


def predict_boost(model, x: np.ndarray) -> np.ndarray:
    import xgboost as xgb
    model.set_param({"device": _device()})
    return model.predict(xgb.DMatrix(x)).astype(np.float32)


# --------------------------------------------------------- walk-forward ----

@dataclass
class Forecast:
    """Out-of-sample forecasts [day, company], NaN outside the test period."""
    parts: dict[str, np.ndarray] = field(default_factory=dict)      # "ridge_20", "boost_5", ...

    def combine(self, keys: list[str] | None = None, mask: np.ndarray | None = None) -> np.ndarray:
        """Average of the daily ranks of all parts."""
        keys = keys or list(self.parts)
        tot = None
        for k in keys:
            v = self.parts[k]
            r = rank_gpu(v, np.isfinite(v) if mask is None else mask & np.isfinite(v))
            tot = r if tot is None else tot + r
        out = tot / len(keys)
        out[~np.isfinite(self.parts[keys[0]])] = np.nan
        return out


def refit_days(days: pd.DatetimeIndex, start: str, months: int = 12) -> list[int]:
    per = pd.date_range(start, days[-1] + pd.Timedelta(days=1), freq=f"{months}MS")
    return sorted({int(days.searchsorted(p)) for p in per if days.searchsorted(p) < len(days)})


def walk_forward(tab: Table, y: dict[int, np.ndarray], days: pd.DatetimeIndex, start: str,
                 columns: np.ndarray | None = None, horizons=(5, 20), learners=("ridge", "boost"),
                 months: int = 12, seeds: int = 1, stop: int | None = None, verbose: bool = False) -> Forecast:
    cols = np.arange(len(tab.names)) if columns is None else columns
    x = tab.x[:, cols]
    stop = stop or len(days)
    fits = [a for a in refit_days(days, start, months) if a < stop]
    fc = Forecast()
    for h in horizons:
        yy = y[h][tab.t, tab.j]
        good = np.isfinite(yy)
        pred = {k: np.full(len(x), np.nan, np.float32) for k in learners}
        for a, b in zip(fits, fits[1:] + [stop]):
            tr = good & (tab.t < a - h)
            te = (tab.t >= a) & (tab.t < b)
            w = day_weights(tab.t[tr], a)
            if "ridge" in learners:
                pred["ridge"][te] = x[te] @ fit_ridge(x[tr], yy[tr], w)
            if "boost" in learners:
                p = sum(predict_boost(fit_boost(x[tr], yy[tr], w, seed=s), x[te]) for s in range(seeds))
                pred["boost"][te] = p / seeds
            if verbose:
                print(f"    h={h:<2d} ab {days[a].date()}: {tr.sum():,} Lernzeilen", flush=True)
        for k in learners:
            fc.parts[f"{k}_{h}"] = tab.grid(pred[k])
    return fc


# ------------------------------------------------------------- scoring ----

def rank_ic(pred: np.ndarray, y: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    ok = np.isfinite(pred) & np.isfinite(y)
    if mask is not None:
        ok &= mask
    a, b = rank_gpu(pred, ok), rank_gpu(y, ok)
    c = (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1) + 1e-12)
    return np.where(ok.sum(1) >= 100, c, np.nan)


def newey_west_t(x: np.ndarray, lags: int) -> float:
    x = x[np.isfinite(x)]
    if len(x) < 60:
        return float("nan")
    e = x - x.mean()
    v = (e @ e) / len(e)
    for l in range(1, lags + 1):
        v += 2 * (1 - l / (lags + 1)) * (e[l:] @ e[:-l]) / len(e)
    return float(x.mean() / np.sqrt(max(v, 1e-18) / len(x)))


def score(pred: np.ndarray, y: np.ndarray, h: int) -> dict[str, float]:
    ic = rank_ic(pred, y)
    return {"ic": float(np.nanmean(ic)), "t": newey_west_t(ic, h), "days": int(np.isfinite(ic).sum())}


# -------------------------------------------------- production ensemble ----

@dataclass
class Ensemble:
    """The model the live bot uses: ridge + several boosted trees per horizon."""
    names: list[str]
    horizons: tuple[int, ...]
    ridge: dict[int, np.ndarray]
    boost: dict[int, list]
    trained_until: str

    def predict_parts(self, x: np.ndarray) -> dict[str, np.ndarray]:
        out = {}
        for h in self.horizons:
            out[f"ridge_{h}"] = x @ self.ridge[h]
            out[f"boost_{h}"] = sum(predict_boost(b, x) for b in self.boost[h]) / len(self.boost[h])
        return out

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        for h in self.horizons:
            for s, b in enumerate(self.boost[h]):
                b.save_model(folder / f"boost_{h}_{s}.ubj")
        meta = {"names": self.names, "horizons": list(self.horizons), "trained_until": self.trained_until,
                "seeds": len(next(iter(self.boost.values()))),
                "ridge": {str(h): self.ridge[h].tolist() for h in self.horizons}}
        (folder / "ensemble.json").write_text(json.dumps(meta), encoding="utf-8")

    @classmethod
    def load(cls, folder: Path) -> "Ensemble":
        import xgboost as xgb
        meta = json.loads((folder / "ensemble.json").read_text(encoding="utf-8"))
        boost = {}
        for h in meta["horizons"]:
            boost[h] = []
            for s in range(meta["seeds"]):
                b = xgb.Booster()
                b.load_model(folder / f"boost_{h}_{s}.ubj")
                boost[h].append(b)
        return cls(names=meta["names"], horizons=tuple(meta["horizons"]), boost=boost,
                   ridge={int(h): np.asarray(c, np.float32) for h, c in meta["ridge"].items()},
                   trained_until=meta["trained_until"])


def train_ensemble(tab: Table, y: dict[int, np.ndarray], days: pd.DatetimeIndex, horizons=(5, 20),
                   seeds: int = 3) -> Ensemble:
    """Fit on everything whose outcome is known today."""
    ridge, boost = {}, {}
    now = len(days) - 1
    for h in horizons:
        yy = y[h][tab.t, tab.j]
        tr = np.isfinite(yy)
        w = day_weights(tab.t[tr], now)
        ridge[h] = fit_ridge(tab.x[tr], yy[tr], w)
        boost[h] = [fit_boost(tab.x[tr], yy[tr], w, seed=s) for s in range(seeds)]
    return Ensemble(list(tab.names), tuple(horizons), ridge, boost, str(days[now].date()))
