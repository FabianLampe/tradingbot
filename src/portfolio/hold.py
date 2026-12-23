"""Shares for the long run, sold when the news turn bad (config/langfristig.yaml).

Most of the account is in shares that are paid for with own money and stay for months or years. The
rest carries the index part with its leverage, which follows the market as in src/portfolio/builder.py.

A share stays as long as the ranking counts it among the better half. Bad news do not sell it blindly:
from 2015 to 2025 the price had already fallen when the exchange opened, and selling every time cost
about 1.5 % a year. They make the bot look more closely. On such a day a share has to belong to the best
fifth, or it is sold at the opening. Whatever was sold is not bought again for half a year.

The rules of the other strategies have own = 0. src/portfolio/builder.py does not know about this.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from src.german import percent
from src.portfolio import gold
from src.portfolio.builder import Plan, _calm, book_risk, market_exposure

# Bad news of a day as a sum of these codes: analysts downgrade the share, the company lowers its forecast,
# the price slumps after the quarterly results, everything written about the company is bad as a whole.
DOWNGRADE, OUTLOOK, SLUMP, GLOOM = 1, 2, 4, 8
FEATURES = ("ear_fresh",)            # what bad_news() reads besides the headlines and the ranking
SLUMP_FROM = -0.10                  # price reaction to the results, compared with the industry
GLOOMY = 0.02                       # the news of this part of all companies count as bad as a whole
SMALLEST = 0.01                     # a purchase below 1 % of the account is not worth it
GROWN = 1.15                        # a winner is cut back once it is this far above its limit


@dataclass
class Rules(gold.Rules):
    own: float = 0.0                # part of the account in shares for the long run, 0 = off
    keep: float = 0.5               # a share stays while it belongs to this best part of the ranking
    strict: float = 0.2             # on a day with bad news it has to belong to this part, 1 = news do not matter
    pause: int = 120                # trading days before a share that was sold may be bought again
    most: float = 3.0               # a winner may grow to this multiple of an equal share


def bad_news(told: np.ndarray, feats: Mapping[str, np.ndarray], ok: np.ndarray, mark: np.ndarray, first: int = 1) -> np.ndarray:
    """Bad news per day and company, known on the morning of that day (sum of the codes above, 0 = none).

    `told`: downgrades and lowered forecasts from the headlines about each company (src/explain/headlines.py).
    `mark` is the score of the news group in the ranking: analysts, tone of the headlines, purchases by
    insiders and what similar headlines did in the past. Days before row `first` stay empty."""
    out = np.zeros(ok.shape, np.uint8)
    now, before = slice(first, len(ok)), slice(first - 1, len(ok) - 1)
    out[now] = told[now] * ok[now]
    e = feats["ear_fresh"]
    out[now] |= (SLUMP * (ok[now] & (e[now] < SLUMP_FROM) & (e[now] != e[before]))).astype(np.uint8)
    for t in range(first, len(ok)):
        k = np.flatnonzero(ok[t] & np.isfinite(mark[t]))
        out[t, k[np.argsort(mark[t, k], kind="stable")[:int(GLOOMY * len(k))]]] |= GLOOM
    return out


def place(score: np.ndarray, ok: np.ndarray, liquid: np.ndarray) -> np.ndarray:
    """Which part of the liquid companies ranks better: 0 = the best one, infinite = no longer ranked."""
    s = np.sort(score[liquid])
    ranked = ok & np.isfinite(score)
    out = np.full(len(score), np.inf)
    out[ranked] = 1 - np.searchsorted(s, score[ranked], side="right") / max(len(s), 1)
    return out


def leaves(where: np.ndarray, news: np.ndarray, rules: Rules) -> np.ndarray:
    """Which shares would have to be sold today."""
    return (where >= rules.keep) | ((news > 0) & (where >= rules.strict))


def plan(score: np.ndarray, ok: np.ndarray, hold: np.ndarray, index_hold: tuple[float, float], past: np.ndarray,
         past_index: np.ndarray, ivol: np.ndarray, sector: np.ndarray, adv: np.ndarray, index_vol: float,
         above_trend: bool, rules: Rules, news: np.ndarray, resting: np.ndarray) -> Plan:
    """Target portfolio for one day, like builder.plan. `news`: bad news of the day; `resting`: sold not long ago."""
    liquid = ok & (adv >= rules.min_adv) & np.isfinite(ivol) & np.isfinite(score)
    if liquid.sum() < 4 * rules.names:
        return Plan(hold.copy(), index_hold, status="no data")
    want = market_exposure(index_vol, above_trend, rules)
    where, equal = place(score, ok, liquid), rules.own / rules.names
    stay = (hold > 0) & ~leaves(where, news, rules)
    target = np.where(stay, hold, 0.0)
    target = np.where(target > GROWN * rules.most * equal, rules.most * equal, target)
    # free places go to the best shares without bad news
    room = np.full(int(sector.max()) + 1, max(1, int(round(rules.sector_max * rules.names))))
    np.subtract.at(room, sector[stay], 1)
    pool = np.flatnonzero(liquid & (hold <= 0) & (news == 0) & ~resting)
    new: list[int] = []
    for j in pool[np.argsort(-score[pool], kind="stable")]:
        if len(new) >= rules.names - int(stay.sum()):
            break
        if room[sector[j]] > 0:
            new.append(int(j))
            room[sector[j]] -= 1
    money = max(rules.own - float(target.sum()), 0.0)
    new = new[:int(money / SMALLEST + 1e-9)]
    if new:
        target[new] = min(money / len(new), 1.5 * equal)
    total = float(target.sum())
    if total > 0 and abs(total - rules.own) > rules.book_step:       # the shares have outgrown the index part, or the other way round
        target = np.minimum(target * rules.own / total, np.maximum(target, rules.most * equal))
    book = np.flatnonzero(target)
    long = float(target.sum())
    beta, risk = book_risk(np.nan_to_num(past[:, book]) @ (target[book] / max(long, 1e-9)), past_index) if len(book) else (1.0, 0.0)
    # the leverage only adds what the shares do not already carry; the shares themselves are never sold for it
    k, cash = 1.0 / rules.lever, max(0.0, 1.0 - long)
    core = min(_calm(max(0.0, want - beta * long), float(sum(index_hold)), rules.book_step), rules.lever * cash)
    x2 = float(np.clip((core - cash) / (1 - k), 0.0, core))          # as in builder.plan: x1 + x2 = core, x1 + x2/lever <= cash
    info = {"market": want, "index_vol": float(index_vol), "above_trend": float(above_trend), "long": long, "short": 0.0,
            "core": core, "beta_long": beta, "beta_short": 0.0, "risk_long": risk, "risk_short": 0.0, "beta": beta * long + core}
    info["risk"] = float(np.sqrt((info["beta"] * index_vol) ** 2 + (long * risk) ** 2))
    return Plan(target, (core - x2, x2), info)


def because_of_news(where: float, news: int, rules: Rules) -> bool:
    """Is a share sold because of the news and not because of its rank? `where` as in place()."""
    return bool(news) and rules.strict <= where < rules.keep


def why_resized(now: float, new: float, rules: Rules) -> str:
    """The reason for buying or selling some more of a share that stays. `now` and `new`: parts of the account."""
    most = rules.most * rules.own / rules.names
    if new < now and now > most:
        return f"ist auf {percent(now, False, 0)} des Kontos gewachsen, mehr als {percent(most, False, 0)} sollen nicht in einer Aktie stecken"
    return f"alle Aktien zusammen sollen {percent(rules.own, False, 0)} des Kontos bleiben"
