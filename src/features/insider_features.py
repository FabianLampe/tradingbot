"""How managers trade their own company's shares, per decision day."""
from __future__ import annotations

import numpy as np
import pandas as pd

import config
from src.data import insiders
from src.features.panel import Market, roll_sum


def insider_features(m: Market, table: pd.DataFrame | None = None) -> dict[str, np.ndarray]:
    d = insiders.load() if table is None else table
    ciks = pd.read_csv(config.META_DIR / "cik.csv", dtype=str, keep_default_na=False)
    d = d[d["role"].isin(["officer", "director"]) & (d["value"] >= insiders.MIN_VALUE)]
    d = d.merge(ciks, on="cik")
    d = d[d["symbol"].isin(m.ids) & (d["filed"] >= pd.to_datetime(d["valid_from"].replace("", "2000-01-01")))]
    d = d.sort_values("filed")
    # the same person buying ten times in a row is still one opinion
    gap = d.groupby(["symbol", "owner", "code"])["filed"].diff().dt.days
    d = d[gap.isna() | (gap > 30)]
    t = m.days.searchsorted(d["filed"] + pd.Timedelta(days=1))        # usable on the next trading day
    keep = (t < len(m.days)) & (t > 0)
    d, t = d[keep], t[keep]
    j = d["symbol"].map({s: i for i, s in enumerate(m.ids)}).to_numpy()
    side = {}
    for code in ("P", "S"):
        g = np.zeros(m.shape, np.float32)
        k = (d["code"] == code).to_numpy()
        np.add.at(g, (t[k], j[k]), 1.0)
        side[code] = g
    buy63, buy126 = roll_sum(side["P"], 63, 1), roll_sum(side["P"], 126, 1)
    sell126 = roll_sum(side["S"], 126, 1)
    return {"ins_buy": np.log1p(buy63),
            "ins_net": (buy126 - sell126) / (buy126 + sell126 + 1.0)}
