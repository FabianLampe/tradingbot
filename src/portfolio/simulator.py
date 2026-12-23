"""Replays the strategy day by day with the costs of a small real account.

Every day: decide at 08:30 New York time with yesterday's closing prices and the
news up to that minute, send orders as numbers of shares, get filled at the
opening auction, pay spread, slippage and overnight financing. A company that is
taken over or goes bankrupt is settled at its last price.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.features.panel import Market, daily_returns
from src.portfolio import extras, hold as longterm, nasdaq
from src.portfolio.builder import Costs, Plan, Rules, plan

COLUMNS = ["date", "ret", "gross", "net", "traded", "cost", "financing", "long", "short", "core",
           "n_long", "n_short", "long_size", "short_size", "x1", "x2", "credit", "margin", "risk"]


@dataclass
class Result:
    daily: pd.DataFrame             # equity curve and diagnostics per day
    weights: np.ndarray             # single-share weights after trading [day, company]
    start: int

    def stats(self, bench: pd.Series | None = None, a=None, b=None) -> dict:
        d = self.daily
        d = d[(d.index >= pd.Timestamp(a or d.index[0])) & (d.index <= pd.Timestamp(b or d.index[-1]))]
        return performance(d["ret"], bench, d)


def performance(ret: pd.Series, bench: pd.Series | None = None, d: pd.DataFrame | None = None) -> dict:
    ret = ret.dropna()
    eq = (1 + ret).cumprod()
    yrs = len(ret) / 252
    out = {"cagr": eq.iloc[-1] ** (1 / yrs) - 1, "vol": ret.std() * np.sqrt(252),
           "sharpe": ret.mean() / ret.std() * np.sqrt(252) if ret.std() > 0 else 0.0,
           "maxdd": (eq / np.maximum(eq.cummax(), 1.0) - 1).min(), "final": eq.iloc[-1], "years": yrs}
    if bench is not None:
        x = bench.reindex(ret.index).fillna(0.0)
        c = np.cov(ret, x)
        beta = c[0, 1] / c[1, 1]
        e = ret - beta * x
        out |= {"beta": beta, "alpha": e.mean() * 252, "alpha_t": e.mean() / e.std() * np.sqrt(len(e)),
                "bench_cagr": (1 + x).prod() ** (1 / yrs) - 1}
    if d is not None and "gross" in d:
        for k in ("cost", "financing", "long", "short", "core"):
            out[k] = d[k].mean() * 252
        out["turnover"] = d["traded"].mean() * 252
        for k in ("gross", "net", "n_long", "n_short", "long_size", "short_size", "x1", "x2", "credit"):
            out["m_" + k] = d[k].mean()
        out["margin_max"] = d["margin"].max()
    return out


def money_market(days: pd.DatetimeIndex) -> np.ndarray:
    """3-month T-bill yield known the day before, as a fraction per year."""
    import config
    m = pd.read_parquet(config.MACRO_DIR / "fred_panel.parquet", columns=["m_us3m"])["m_us3m"]
    r = m.reindex(m.index.union(days)).ffill().shift(1).reindex(days).ffill().bfill()
    return (r.to_numpy(np.float64) / 100).clip(0.0, 0.12)


def market_volatility(bench: pd.DataFrame) -> np.ndarray:
    """Expected daily volatility of the S&P 500: recent month and half-year, known that day."""
    r = bench["ac"].pct_change(fill_method=None)
    v = np.sqrt(0.6 * r.rolling(21, min_periods=15).var() + 0.4 * r.rolling(126, min_periods=40).var())
    return v.clip(lower=0.006).ffill().shift(1).bfill().to_numpy()


def above_trend(bench: pd.DataFrame, n: int = 200) -> np.ndarray:
    """Was the S&P 500 above its 200-day average at yesterday's close?"""
    c = bench["ac"].ffill()
    return (c > c.rolling(n, min_periods=60).mean()).shift(1, fill_value=True).to_numpy(bool)


def trade_days(days: pd.DatetimeIndex, weekday: int | None) -> np.ndarray:
    """Days on which the portfolio is rearranged: every day, or once a week on the
    given weekday (0 = Monday; the next trading day if the exchange is closed)."""
    if weekday is None:
        return np.ones(len(days), bool)
    week = (days - pd.to_timedelta((days.day_of_week - weekday) % 7, unit="D")).normalize()
    return np.r_[True, week[1:] != week[:-1]]


class Planner:
    """Hands `plan` exactly what was known on the morning of day `t`. The simulator and
    the live bot both ask this class, so that they cannot drift apart."""

    def __init__(self, m: Market, score: np.ndarray, ok: np.ndarray, ivol: np.ndarray,
                 rules: Rules = Rules(), weekday: int | None = None, legs: dict[str, pd.DataFrame] | None = None,
                 news: np.ndarray | None = None, shorted: np.ndarray | None = None):
        self.m, self.score, self.ok, self.ivol, self.rules = m, score, ok, ivol, rules
        self.extras = [e for e in getattr(rules, "extras", ()) if e.swing]     # gold and Bitcoin
        self.want = {e.symbol: extras.wanted(legs[e.symbol]["ac"], e).to_numpy() for e in self.extras}
        self.vol = market_volatility(m.bench) * np.sqrt(252)
        self.trend = above_trend(m.bench)
        self.trade = trade_days(m.days, weekday)
        self.past = daily_returns(m)
        self.past_index = np.nan_to_num(m.bench["ac"].pct_change(fill_method=None).to_numpy(np.float64))
        self.news = news                                     # see hold.bad_news, only for shares held for the long run
        self.shorted = shorted                               # part of each share that is sold short, for those who look at it
        self.sold = np.full(m.shape[1], -10 ** 6)            # row of the day each share was last sold

    def __call__(self, t: int, hold: np.ndarray, index_hold: tuple[float, float]) -> Plan:
        score = self.score[t] if self.shorted is None else nasdaq.playable(self.score[t], self.shorted[t], self.rules)
        known = (score, self.ok[t], hold, index_hold, self.past[t - 252:t], self.past_index[t - 252:t],
                 self.ivol[t], self.m.sector, self.m.adv[t], float(self.vol[t]), bool(self.trend[t]), self.rules)
        if getattr(self.rules, "own", 0.0):
            return longterm.plan(*known, self.news[t], t - self.sold < self.rules.pause)
        return plan(*known)

    def resized(self, t: int, e: extras.Extra, now: float) -> float:
        """New part of the account in gold or Bitcoin; `now` = the part it has at yesterday's close."""
        return extras.resize(now, float(self.want[e.symbol][t]), e)


def simulate(m: Market, score: np.ndarray, ok: np.ndarray, ivol: np.ndarray, start: int,
             stop: int, costs: Costs = Costs(), rules: Rules = Rules(), weekday: int | None = None,
             rf: np.ndarray | None = None, on_plan=None, legs: dict[str, pd.DataFrame] | None = None,
             news: np.ndarray | None = None, shorted: np.ndarray | None = None) -> Result:
    """`score` per decision day and company: high = expected to beat its peers.
    `legs` (see nasdaq.leg_prices) only for strategies that hold gold or Bitcoin, `news` (see hold.bad_news) only for
    those that hold shares for the long run, `shorted` (see short_features.sold_short) for those that pay for borrowing."""
    T, N = m.shape
    rf = money_market(m.days) if rf is None else rf
    planner = Planner(m, score, ok, ivol, rules, weekday, legs, news, shorted)
    last_close = pd.DataFrame(m.ac).ffill().to_numpy(np.float64)
    price = np.where(np.isfinite(m.ao), m.ao, last_close).astype(np.float64)      # open, else last price
    b_open, b_close = m.bench["ao"].to_numpy(np.float64), m.bench["ac"].to_numpy(np.float64)
    beside, side_close, side_open, side_cost = planner.extras, [], [], []
    for e in beside:
        p = legs[e.symbol]
        side_close.append(p["ac"].ffill().to_numpy(np.float64))
        side_open.append(p["ao"].fillna(p["ac"].ffill().shift(1)).to_numpy(np.float64))
        side_cost.append(costs.one_way(p["adv"].to_numpy(np.float64)) if e.fee is None else np.full(T, e.fee * costs.spread_mult))
    dates = m.days
    hold, x1, x2, side = np.zeros(N), 0.0, 0.0, [0.0] * len(beside)     # values at today's open / equity; side = gold, Bitcoin
    side_rows = []
    rows, weights = [], np.zeros((stop - start, N), np.float32)
    res = rules.reserve
    risk_now = 0.0
    for t in range(start, stop):
        traded = cost = 0.0
        hold[(hold != 0) & ~np.isfinite(m.ao[t])] = 0.0   # no longer quoted: paid out in cash
        if planner.trade[t] or t == start:
            held = hold != 0
            gap = np.ones(N)                              # opening price / yesterday's close
            can = np.isfinite(m.ao[t]) & np.isfinite(last_close[t - 1]) & (last_close[t - 1] > 0)
            gap[can] = m.ao[t, can] / last_close[t - 1, can]
            g_ix = b_open[t] / b_close[t - 1]
            # what the bot sees before the open: everything valued at yesterday's close
            eq = 1.0 - (hold[held] * (1 - 1 / gap[held])).sum() - (x1 + x2) * (1 - 1 / g_ix)
            for k, v in enumerate(side):
                if v:
                    eq -= v * (1 - side_close[k][t - 1] / side_open[k][t])
            p = planner(t, hold / gap / eq, (x1 / g_ix / eq, x2 / g_ix / eq))
            if on_plan is not None:
                on_plan(t, p)
            if p.status == "ok":
                new = np.where(can, p.weights * eq * gap, hold)
                n1, n2 = p.index[0] * eq * g_ix, p.index[1] * eq * g_ix
                delta = np.abs(new - hold)
                planner.sold[(hold != 0) & (new == 0)] = t
                dx = abs(n1 - x1) + abs(n2 - x2) / rules.lever
                traded = float(delta.sum() + dx)
                cost = float((delta * costs.one_way(m.adv[t])).sum() + dx * costs.index_bps * 1e-4 * costs.spread_mult)
                hold, x1, x2, risk_now = new, n1, n2, p.info["risk"]
                for k, e in enumerate(beside):
                    if not side[k] and not planner.want[e.symbol][t]:
                        continue
                    g = side_open[k][t] / side_close[k][t - 1]
                    v = planner.resized(t, e, side[k] / g / eq) * eq * g
                    traded += abs(v - side[k])
                    cost += abs(v - side[k]) * float(side_cost[k][t])
                    side[k] = v
        weights[t - start] = hold
        up, dn = hold > 0, hold < 0
        long, short = hold[up].sum(), -hold[dn].sum()
        # gold and Bitcoin are paid with credit, only their margin takes cash away from the rest
        both = sum(side)
        need = x1 + x2 / rules.lever + long + res * short + sum(e.reserve * v for e, v in zip(beside, side))
        credit = max(0.0, (need - 1.0) / (1 - res)) + both
        if t + 1 >= T or not np.isfinite(b_open[t + 1]):
            break
        nights = (dates[t + 1] - dates[t]).days / 365.0
        fin = ((rf[t] + costs.fin_long) * credit - (rf[t] - costs.fin_short) * short
               + costs.etf_fee * x1 + costs.lever_cost(rules.lever, rf[t]) * x2 + sum(e.rate * v for e, v in zip(beside, side))
               - (0.0 if shorted is None else float(hold[dn] @ nasdaq.borrow_fee(shorted[t, dn], rules)))) * nights
        x = np.zeros(N)
        held = up | dn
        x[held] = np.nan_to_num(price[t + 1, held] / price[t, held] - 1)
        ix = b_open[t + 1] / b_open[t] - 1
        pnl = hold * x
        core = (x1 + x2) * ix
        moves = [side_open[k][t + 1] / side_open[k][t] - 1 if v else 0.0 for k, v in enumerate(side)]
        ret = float(pnl.sum() + core + sum(v * i for v, i in zip(side, moves)) - cost - fin)
        rows.append((dates[t], ret, long + short + x1 + x2 + both, long - short + x1 + x2 + both, traded, cost, fin,
                     float(pnl[up].sum()), float(pnl[dn].sum()), core, int(up.sum()), int(dn.sum()), long, short,
                     x1, x2, credit, rules.margin_rate * (credit - both + short) + sum(e.margin * v for e, v in zip(beside, side)), risk_now))
        side_rows.append([x for v, i in zip(side, moves) for x in (v * i, v)])
        if ret <= -0.95:                                  # account wiped out
            break
        hold = hold * (1 + x) / (1 + ret)
        x1, x2 = x1 * (1 + ix) / (1 + ret), x2 * max(1 + rules.lever * ix, 0.0) / (1 + ret)
        side = [v * (1 + i) / (1 + ret) for v, i in zip(side, moves)]
    d = pd.DataFrame(rows, columns=COLUMNS).set_index("date")
    for k, e in enumerate(beside):                           # its gain per day and its size after trading
        d[e.key], d[f"{e.key}_size"] = np.array(side_rows).reshape(-1, 2 * len(beside)).T[2 * k:2 * k + 2]
    d["equity"] = (1 + d["ret"]).cumprod()
    return Result(d, weights, start)


def benchmark(m: Market) -> pd.Series:
    """SPY from open to open, matching the strategy's daily returns."""
    ao = m.bench["ao"]
    return (ao.shift(-1) / ao - 1).rename("SPY")
