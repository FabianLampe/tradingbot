"""Turns the ranking into a portfolio: what to buy, what to sell short, how much of each.

  long book    the best-ranked shares, bought with own cash (no overnight interest)
  short book   the worst-ranked shares, sold short with CFDs
  index core   S&P 500 ETF and a leveraged ETF, the cheapest leverage a private
               investor gets; brings the account to the intended market exposure

How much market risk the account carries is decided first: more in calm rising
markets, less when prices swing or fall below their 200-day average. Tested on
1951-2025 this earned more than the index with smaller losses, while constant 2x
leverage lost up to 88 %.

Which shares belong to a book follows simple rules: best rank, calm shares weigh
more, no sector dominates, a share leaves only after a clear drop in rank. An
optimiser over single shares was tested and did worse: it treats trend and quality
as common risks and hedges away exactly what earns the money.

A second strategy (config/risiko.yaml) makes few big bets instead of a broad long
book: the surer the bot is of a share, the more money it gets, up to all of it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

HORIZON = 40                        # trading days a single bet looks ahead
PREMIUM = 0.08 / 252                # what the stock market usually earns beyond interest, per day
SMALLEST_BET = 0.05                 # smaller stakes are not worth a position


@dataclass
class Costs:
    """Yearly rates and one-way trading costs of a retail account."""
    fin_long: float = 0.03          # CFD long: money-market rate + this
    fin_short: float = 0.03         # CFD short: money-market rate - this is credited
    etf_fee: float = 0.001          # ordinary index ETF
    lev_fee_2x: float = 0.018       # leveraged ETF: fee and swap costs per year on its value,
    lev_fee_3x: float = 0.025       # besides the interest; fitted to SSO and UPRO 2013-2025
    index_bps: float = 3.0          # one-way cost of trading the ETFs
    spread_mult: float = 1.0        # for sensitivity tests

    def lever_cost(self, lever: float, rf: float) -> float:
        """Yearly cost of one unit of exposure through the leveraged ETF."""
        fee = self.lev_fee_2x + (self.lev_fee_3x - self.lev_fee_2x) * (lever - 2.0)
        return ((lever - 1.0) * rf + fee) / lever

    def one_way(self, adv_usd: np.ndarray) -> np.ndarray:
        """Half spread plus slippage as a fraction, by traded value per day."""
        a = np.nan_to_num(adv_usd, nan=0.0)
        bps = np.select([a >= 500e6, a >= 100e6, a >= 30e6], [4.0, 6.0, 10.0], default=18.0)
        return bps * 1e-4 * self.spread_mult


@dataclass
class Rules:
    # market exposure
    dial: float = 2.0               # the risk dial: market exposure in normal times
    usual_vol: float = 0.15         # volatility of the S&P 500 in normal times
    below_trend: float = 0.5        # share of the exposure kept below the 200-day average
    max_beta: float = 2.0
    lever: float = 3.0              # the leveraged ETF: 2 or 3 times the index per day
    # books
    long_book: float = 0.5          # largest size of the long book / equity
    long_min: float = 0.3           # this much always goes into selected shares
    short_book: float = 0.5         # largest size of the short book / equity
    short_risk: float = 0.08        # yearly risk the short book may add beyond the market's
    names: int = 25                 # shares per book
    leave: float = 3.0              # a share leaves when its rank is worse than names * leave
    sector_max: float = 0.30        # largest share of one sector in a book (by number)
    min_adv: float = 30e6           # traded value per day in USD
    short_max_vol: float = 0.045    # no shorts in shares with larger daily swings (squeezes)
    # few big bets instead of a broad long book
    bet: float = 0.0                # stake per share as a fraction of Kelly's formula, 0 = off
    credit: float = 0.0             # this much may be borrowed to bring the core to its target
    # ranking
    analyst: float = 0.0            # weight of the forecasts of the own analyst in the score, 1 = as in its exam, 0 = off
    # account
    margin_rate: float = 0.20       # ESMA: 20 % margin for share CFDs
    margin_buffer: float = 2.0      # cash kept per euro of margin
    # trade only when it matters
    drift: float = 0.35             # a position is resized once it is this far off target
    book_step: float = 0.08         # a book or the core is resized once it is this far off (of equity)

    @property
    def reserve(self) -> float:
        """Cash tied up per unit of short exposure."""
        return self.margin_rate * self.margin_buffer


@dataclass
class Plan:
    weights: np.ndarray             # target weight per company (fraction of equity)
    index: tuple[float, float]      # exposure through the plain and the leveraged ETF
    info: dict[str, float] = field(default_factory=dict)      # why: market state, books, risk
    status: str = "ok"


def market_exposure(index_vol: float, above_trend: bool, rules: Rules) -> float:
    b = rules.dial * rules.usual_vol / max(index_vol, 0.09) * (1.0 if above_trend else rules.below_trend)
    return float(np.clip(b, 0.0, rules.max_beta))


def pick(score: np.ndarray, allowed: np.ndarray, held: np.ndarray, sector: np.ndarray, rules: Rules) -> np.ndarray:
    """Members of one book: `score` high = good. Returns column numbers, best first."""
    pool = np.flatnonzero(allowed & np.isfinite(score))
    order = pool[np.argsort(-score[pool], kind="stable")]
    keep = [j for j in order[:int(rules.names * rules.leave)] if held[j]][:rules.names]
    count = np.zeros(int(sector.max()) + 1, int)
    np.add.at(count, sector[keep], 1)
    room = max(1, int(round(rules.sector_max * rules.names)))
    book, chosen = list(keep), set(keep)
    for j in order[:rules.names * 6]:
        if len(book) >= rules.names:
            break
        if j not in chosen and count[sector[j]] < room:
            book.append(j)
            count[sector[j]] += 1
    place = {j: i for i, j in enumerate(order)}
    return np.array(sorted(book, key=place.__getitem__), int)


def inner_weights(book: np.ndarray, ivol: np.ndarray) -> np.ndarray:
    """Calm shares get more money, so that every position risks about the same."""
    if not len(book):
        return np.zeros(0)
    w = 1.0 / np.maximum(ivol[book].astype(np.float64), 0.010)
    w = np.minimum(w / w.sum(), 2.5 / len(book))
    return w / w.sum()


def outlook(score: np.ndarray, ivol: np.ndarray, index_vol: float) -> tuple[np.ndarray, np.ndarray]:
    """(expected gain, variance) of every share over the horizon: what the ranking promises plus what the market usually earns."""
    return score * ivol + HORIZON * PREMIUM, HORIZON * (ivol.astype(np.float64) ** 2 + index_vol ** 2 / 252)


def bets(score: np.ndarray, allowed: np.ndarray, held: np.ndarray, ivol: np.ndarray, index_vol: float,
         rules: Rules) -> tuple[np.ndarray, np.ndarray]:
    """Few shares and the part of the money each one gets: (column numbers, stakes, together at most 1).

    Kelly's formula says that the best stake is expected gain / variance. Forecasts are never as good as they
    look, so only the fraction `rules.bet` of it is used. Shares that are held and still rank well are served
    first, then the best new ones, until the money is spent. One very sure and calm share can get everything.
    """
    pool = np.flatnonzero(allowed & np.isfinite(score))
    order = pool[np.argsort(-score[pool], kind="stable")]
    keep = [j for j in order[:int(rules.names * rules.leave)] if held[j]]
    known = set(keep)
    gain, risk = outlook(score, ivol, index_vol)
    book, stakes, left = [], [], 1.0
    for j in keep + [j for j in order[:rules.names * 5] if j not in known]:
        if len(book) >= rules.names or left < SMALLEST_BET:
            break
        stake = min(rules.bet * float(gain[j] / risk[j]), left)
        if stake >= SMALLEST_BET:
            book.append(j)
            stakes.append(stake)
            left -= stake
    return np.array(book, int), np.array(stakes, np.float64)


def book_risk(r_book: np.ndarray, r_index: np.ndarray) -> tuple[float, float]:
    """(beta, yearly risk beyond the market) from the last year; the last quarter counts half."""
    def one(b, i):
        v = max(float(i.var()), 1e-8)
        beta = float(np.cov(b, i)[0, 1] / v)
        return beta, float((b - beta * i).var())
    b1, v1 = one(r_book, r_index)
    b2, v2 = one(r_book[-63:], r_index[-63:])
    return float(np.clip(0.5 * (b1 + b2), 0.2, 2.5)), float(np.sqrt(252 * 0.5 * (v1 + v2)))


def _calm(new: float, old: float, step: float) -> float:
    return old if old > 0.05 and new > 0.05 and abs(new - old) < step else new


def plan(score: np.ndarray, ok: np.ndarray, hold: np.ndarray, index_hold: tuple[float, float], past: np.ndarray,
         past_index: np.ndarray, ivol: np.ndarray, sector: np.ndarray, adv: np.ndarray, index_vol: float,
         above_trend: bool, rules: Rules = Rules()) -> Plan:
    """Target portfolio for one day.

    score        ranking, high = expected to beat its peers
    hold         current weights; index_hold the current index exposure (plain, leveraged)
    past         daily returns of the last year [days, companies], past_index of the S&P 500
    index_vol    expected yearly volatility of the S&P 500
    above_trend  is the S&P 500 above its 200-day average?
    """
    liquid = ok & (adv >= rules.min_adv) & np.isfinite(ivol)
    if liquid.sum() < 4 * rules.names:
        return Plan(hold.copy(), index_hold, status="no data")
    want = market_exposure(index_vol, above_trend, rules)
    info = {"market": want, "index_vol": float(index_vol), "above_trend": float(above_trend)}
    books, risk = {}, {}
    for side, s, allowed in ((1, score, liquid), (-1, -score, liquid & (ivol <= rules.short_max_vol))):
        if side > 0 and rules.bet > 0:
            b, w = bets(s, allowed, hold > 0, ivol, index_vol, rules)
            stake = float(w.sum())
            w = w / max(stake, 1e-9)
        else:
            b = pick(s, allowed, hold * side > 0, sector, rules)
            w = inner_weights(b, ivol)
        books[side] = (b, w)
        risk[side] = book_risk(np.nan_to_num(past[:, b]) @ w, past_index)
    now = {1: float(hold[hold > 0].sum()), -1: float(-hold[hold < 0].sum())}
    size = {-1: min(rules.short_book, rules.short_risk / max(risk[-1][1], 0.05))}
    size[-1] = _calm(size[-1], now[-1], rules.book_step)
    # As many single shares as fit without buying on expensive credit. Beyond the
    # guaranteed minimum, the core has priority: it needs cash for the market exposure.
    beta_l, beta_s = risk[1][0], risk[-1][0]
    k = 1.0 / rules.lever
    room = 1.0 - rules.reserve * size[-1] - k * (want + beta_s * size[-1])
    if rules.bet > 0:                                        # the bets decide themselves how much money they need
        size[1] = min(stake, want / beta_l)
    else:
        size[1] = float(np.clip(room / max(1.0 - k * beta_l, 0.1), rules.long_min, rules.long_book))
        size[1] = min(size[1], want / beta_l)
        size[1] = _calm(size[1], now[1], rules.book_step)
    size = {side: v if v >= 0.05 else 0.0 for side, v in size.items()}
    target = np.zeros(len(score))
    for side, (b, w) in books.items():
        t = np.zeros(len(score))
        t[b] = w * size[side]
        h = np.maximum(hold * side, 0.0)
        near = (t > 0) & (h > 0) & (np.abs(h / np.maximum(t, 1e-9) - 1) < rules.drift)
        t[near] = h[near]
        target += side * t
    long, short = float(target[target > 0].sum()), float(-target[target < 0].sum())
    core = max(0.0, want - beta_l * long + beta_s * short)
    core = _calm(core, float(sum(index_hold)), rules.book_step)
    free = 1.0 - long - rules.reserve * short                # below zero when the shares have grown beyond the account
    cash = max(0.0, free)
    core = min(core, rules.lever * max(0.0, free + rules.credit * (1 - rules.reserve)))
    x2 = float(np.clip((core - cash) / (1 - k), 0.0, core))  # x1 + x2 = core, x1 + x2/lever <= cash (+ credit)
    info |= {"long": long, "short": short, "core": core, "beta_long": beta_l, "beta_short": beta_s,
             "risk_long": risk[1][1], "risk_short": risk[-1][1], "beta": beta_l * long - beta_s * short + core}
    info["risk"] = float(np.sqrt((info["beta"] * index_vol) ** 2 + (long * risk[1][1]) ** 2
                                 + (short * risk[-1][1]) ** 2))
    return Plan(target, (core - x2, x2), info)
