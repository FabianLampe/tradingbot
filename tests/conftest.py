import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import calendar                      # noqa: E402
from src.features.panel import Market              # noqa: E402
from src.portfolio import strategies               # noqa: E402


@pytest.fixture(autouse=True)
def invented_accounts(monkeypatch, tmp_path):
    """No test may ever touch a real paper account."""
    monkeypatch.setattr(strategies, "EXAM", tmp_path / "hidden.json")                            # whatever the real exam said
    own = tuple(replace(s, account=tmp_path / s.account.name) for s in strategies.ALWAYS)
    monkeypatch.setattr(strategies, "ALL", own)
    monkeypatch.setattr(strategies, "BOT", own[0])
    monkeypatch.setattr(strategies, "RISK", own[1])
    monkeypatch.setattr(strategies, "GOLD", own[2])
    monkeypatch.setattr(strategies, "HOLD", own[3])
    monkeypatch.setattr(strategies, "NASDAQ", own[4])
    monkeypatch.setattr(strategies, "ANALYST", replace(strategies.ANALYST, account=tmp_path / strategies.ANALYST.account.name))
    guest = replace(strategies.SONNET, account=tmp_path / strategies.SONNET.account.name)
    monkeypatch.setattr(strategies, "SONNET", guest)
    monkeypatch.setattr(strategies, "GUESTS", (guest,))


@pytest.fixture(scope="session")
def market() -> Market:
    """300 invented companies over three years, driven by one market factor."""
    rng = np.random.default_rng(7)
    days = calendar.trading_days("2020-01-02", "2022-12-30")
    T, N = len(days), 300
    f = rng.normal(0.0004, 0.010, T)
    beta = rng.uniform(0.6, 1.6, N)
    night = 0.4 * f[:, None] * beta + rng.normal(0, 0.007, (T, N))
    day = 0.6 * f[:, None] * beta + rng.normal(0, 0.012, (T, N))
    close = 50 * np.cumprod((1 + night) * (1 + day), axis=0)
    prev = np.vstack([np.full((1, N), 50.0), close[:-1]])
    open_ = prev * (1 + night)
    gone = rng.choice(N, 6, replace=False)                 # six companies disappear on the way
    for k, j in enumerate(gone):
        close[400 + 40 * k:, j] = np.nan
        open_[400 + 40 * k:, j] = np.nan
    spy_c = 300 * np.cumprod(1 + f)
    spy_o = np.r_[300.0, spy_c[:-1]] * (1 + 0.4 * f)
    member = np.isfinite(close)
    adv = np.broadcast_to(rng.choice([20e6, 60e6, 200e6, 900e6], N), (T, N)).astype(np.float32).copy()
    a32 = lambda v: v.astype(np.float32)
    return Market(
        days=days, ids=[f"F{i:03d}" for i in range(N)], ao=a32(open_), ac=a32(close), px=a32(close),
        dvol=adv, hi=a32(np.fmax(open_, close)), lo=a32(np.fmin(open_, close)), member=member, sp500=member,
        adv=adv, sector=np.arange(N) % 10, industry=np.arange(N) % 40,
        sector_names=[f"S{i}" for i in range(10)], industry_names=[f"I{i}" for i in range(40)],
        bench=pd.DataFrame({"ao": spy_o, "ac": spy_c}, index=days))


@pytest.fixture(scope="session")
def signal(market):
    """(score, tradable, ivol) as the model would deliver them."""
    rng = np.random.default_rng(3)
    T, N = market.shape
    base = rng.normal(0, 1, N)
    score = np.stack([base + rng.normal(0, 0.3, N) for _ in range(T)]).astype(np.float32)
    ok = np.zeros((T, N), bool)
    ok[1:] = np.isfinite(market.ac[:-1])
    ivol = np.broadcast_to(rng.uniform(0.008, 0.055, N), (T, N)).astype(np.float32)
    return score, ok, ivol
