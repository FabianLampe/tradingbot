"""Looks back at the backtest: every position with its forecast, its reasons and what came of it.

Everything is computed from what was known on the morning of the decision, with the same
functions that explain today's plan. scripts/run_backtest.py writes the result, the
dashboard shows it on the page "Rückblick".
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data import names
from src.explain import headlines, reasons
from src.features import panel
from src.model.ranking import SELLERS, Ranking
from src.portfolio import builder, hold, nasdaq, simulator
from src.portfolio.builder import HORIZON, Rules

GROUPS = 10
LATER = 120                                      # trading days a sold share is still followed


def runs(weights: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Positions in a table [day, company] of weights: (company, first row, row of the sale).
    A sale in the row after the last one means that the position is still open."""
    side = np.sign(weights)
    edge = np.zeros((1, side.shape[1]))
    j, t = np.nonzero((np.diff(np.vstack([edge, side, edge]), axis=0) != 0).T)
    opens = np.append(side, edge, axis=0)[t, j] != 0
    k = np.flatnonzero(opens)                                # the next change of the same company ends it
    return j[k], t[k], t[k + 1]


def standing(r: Ranking, score: np.ndarray, ok: np.ndarray, t: np.ndarray, j: np.ndarray) -> pd.DataFrame:
    """Rank, number of ranked companies and points of every group for pairs of day and company."""
    out = np.full((len(t), 2 + len(r.parts)), np.nan)
    for day in np.unique(t):
        k = np.flatnonzero(t == day)
        ranked = ok[day] & np.isfinite(r.slow[day])
        s = np.sort(score[day, ranked])
        out[k, 0] = np.where(ranked[j[k]], len(s) - np.searchsorted(s, score[day, j[k]], side="right") + 1, np.nan)
        out[k, 1] = len(s)
        for c, v in enumerate(reasons.contributions(r, day).values()):
            out[k, 2 + c] = v[j[k]]
    return pd.DataFrame(out, columns=["rank", "of", *r.parts])


def _friends(x, t: int, j: int) -> list[str]:
    b = x.graph.block(t)
    w = x.graph.w[b, j]
    return [str(x.m.ids[x.graph.idx[b, j, q]]) for q in np.argsort(-w)[:3] if w[q] > 0]


def why_closed(long: bool, was: pd.Series, now: pd.Series, fact: pd.Series, friends: list[str], rules: Rules,
               stake: float = np.nan, news: str = "") -> str:
    """`was` and `now`: rank and points on the day of the purchase and of the sale. `stake`: see _still_good,
    `news`: see _bad_news."""
    if not fact["quoted"]:
        return "wird nicht mehr gehandelt, meist nach einer Übernahme"
    if not np.isfinite(now["rank"]):
        return "gehört nicht mehr zu den 1.500 meistgehandelten Firmen mit aktuellem Quartalsbericht und Kurs über 5 $"
    if news:
        return f"{news}. Mit Rang {now['rank']:.0f} von {now['of']:.0f} nicht gut genug, um trotzdem zu bleiben"
    if fact["adv"] < rules.min_adv and not getattr(rules, "own", 0.0):
        return "wird zu wenig gehandelt"
    if not long and fact["vol"] > rules.short_max_vol:
        return "schwankt zu stark für einen Leerverkauf"
    if not long and fact["sold_short"] > getattr(rules, "crowded", np.inf):
        return f"{reasons.too_crowded(fact['sold_short'])} (Rang {now['rank']:.0f})"
    if np.isfinite(stake):
        return f"{reasons.bet_ended(stake)} (Rang {now['rank']:.0f})"
    change = (now - was).drop(["rank", "of"]).sort_values(ascending=long)
    text = []
    for g in [g for g, v in change.items() if (v < -0.15 if long else v > 0.15)][:2]:
        turned = now[g] < 0 if long else now[g] > 0
        text.append(reasons.phrase(g, not long, fact, friends) if turned else
                    f"{'mehr' if long else 'weniger'} Leerverkäufe durch andere als am Anfang" if g == SELLERS else
                    f"{g} {'schwächer als beim Kauf' if long else 'besser als beim Leerverkauf'}")
    move = f"Rang von {was['rank']:.0f} auf {now['rank']:.0f} {'gefallen' if long else 'gestiegen'}"
    return f"{move}: {'; '.join(text)}" if text else move


def _still_good(x, score: np.ndarray, t: np.ndarray, j: np.ndarray, vol: np.ndarray, rules: Rules) -> np.ndarray:
    """With few big bets a share can be sold although it still ranks well: the stake it would deserve on
    that day. NaN if its rank is the reason, as always in a broad portfolio."""
    if not rules.bet:
        return np.full(len(t), np.nan)
    liquid = x.ok & (x.m.adv >= rules.min_adv) & np.isfinite(score)
    better = np.array([(score[d, liquid[d]] > score[d, k]).sum() for d, k in zip(t, j)])
    gain, risk = builder.outlook(score[t, j], x.ivol[t, j], vol[t])
    return np.where(liquid[t, j] & (better < rules.names * rules.leave), rules.bet * gain / risk, np.nan)


def _bad_news(x, score: np.ndarray, t: np.ndarray, j: np.ndarray, fact: pd.DataFrame, rules: Rules, news: np.ndarray | None) -> list[str]:
    """Shares for the long run: the bad news behind a sale with its headline. Empty if the rank is the reason."""
    out = [""] * len(t)
    if not getattr(rules, "own", 0.0):
        return out
    liquid = x.ok & (x.m.adv >= rules.min_adv) & np.isfinite(score) & np.isfinite(x.ivol)
    k = [i for i, (d, c) in enumerate(zip(t, j))
         if hold.because_of_news(hold.place(score[d], x.ok[d], liquid[d])[c], news[d, c], rules)]
    sales = pd.DataFrame({"symbol": np.array(x.m.ids)[j[k]], "t": t[k], "code": news[t[k], j[k]]})
    for i, code, title in zip(k, sales["code"], headlines.of_the_past(x.m.days, sales)):
        out[i] = reasons.bad_news(int(code), fact.iloc[i], title)
    return out


def _afterwards(price: np.ndarray, index: np.ndarray, ok: np.ndarray, b: np.ndarray, j: np.ndarray, sold: np.ndarray) -> pd.DataFrame:
    """What a share and the S&P 500 did in the LATER days after its sale in row `b`, and which part of all tradable
    companies did worse than the index in that time. NaN if these days are not over yet."""
    end = b + LATER
    known = sold & (end < len(price))
    out = pd.DataFrame(np.nan, index=range(len(b)), columns=["after", "after_index", "after_guess"])
    for i in np.flatnonzero(known):
        others = price[end[i], ok[b[i]]] / price[b[i], ok[b[i]]] - 1
        change = index[end[i]] / index[b[i]] - 1
        out.iloc[i] = price[end[i], j[i]] / price[b[i], j[i]] - 1, change, np.mean(others[np.isfinite(others)] < change)
    return out


def _book(m, weights: np.ndarray, equity: np.ndarray, start: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """At every opening: price and gain so far of each share, and the value of the account (1 = starting capital)."""
    last = pd.DataFrame(m.ac).ffill().to_numpy()
    price = np.where(np.isfinite(m.ao), m.ao, last).astype(np.float64)[start:start + len(weights) + 1]
    worth = np.r_[1.0, equity]
    gain = np.nan_to_num(weights * (price[1:] / price[:-1] - 1)) * worth[:-1, None]
    return price, np.vstack([np.zeros((1, gain.shape[1])), np.cumsum(gain, axis=0)]), worth


def trades(x, r: Ranking, score: np.ndarray, weights: np.ndarray, equity: np.ndarray, start: int, rules: Rules,
           news: np.ndarray | None = None) -> pd.DataFrame:
    """One row per position. `weights` [day, company] begin at row `start` of the market,
    `equity` is the value of the account after each of these days (1 = start), `news` see hold.bad_news."""
    m, n = x.m, len(weights)
    price, gain, _ = _book(m, weights, equity, start)
    j, a, b = runs(weights)
    done = b < n
    t0, t1 = start + a, start + b
    long = weights[a, j] > 0
    vol = simulator.market_volatility(m.bench) * np.sqrt(252)
    promised, risk = builder.outlook(score[t0, j], x.ivol[t0, j], vol[t0])
    size = [f"{reasons.bet(weights[p, k], g, v)}; " if rules.bet else "" for p, k, g, v in zip(a, j, promised, risk)]
    still = _still_good(x, score, t1, j, vol, rules)
    was, now = standing(r, score, x.ok, t0, j), standing(r, score, x.ok, t1, j)
    f0, f1 = reasons.facts(x, t0, j), reasons.facts(x, t1, j)
    f1["quoted"] = np.isfinite(m.ao[t1, j])
    bad = [""] * len(j)
    for k, text in zip(np.flatnonzero(done), _bad_news(x, score, t1[done], j[done], f1[done], rules, news)):
        bad[k] = text
    move = price[b, j] / price[a, j] - 1
    points = was[list(r.parts)]
    sign = np.where(long, 1.0, -1.0)
    open_ = m.bench["ao"].to_numpy(np.float64)
    index = open_[t1] / open_[t0] - 1                        # what the S&P 500 did in the same days
    after = _afterwards(price, open_[start:], x.ok[start:], b, j, done & f1["quoted"].to_numpy())
    other = [price[q, x.ok[s]] / price[p, x.ok[s]] - 1 for p, q, s in zip(a, b, t0)]
    called = names.table()
    d = pd.DataFrame({
        "symbol": np.array(m.ids)[j], "name": [called.get(m.ids[k], m.ids[k]) for k in j],
        "sector": np.array(m.sector_names)[m.sector[j]], "long": long,
        "opened": m.days[t0], "closed": pd.Series(m.days[t1]).where(done), "days": b - a,
        "rank": was["rank"], "of": was["of"], "forecast": r.alpha(x.ivol, HORIZON)[t0, j],
        "weight": np.abs(weights[a, j]), "most": [float(np.abs(weights[p:q, k]).max()) for p, q, k in zip(a, b, j)],
        "move": move, "gain": gain[b, j] - gain[a, j],
        "index": index, "right": np.where(long, move > index, move < index),
        # how often a share picked at random would have been right on the same side in the same days
        "guess": [np.mean(o > i if up else o < i) for o, i, up in zip(other, index, long)],
        "main": np.array(list(r.parts))[(points.to_numpy() * sign[:, None]).argmax(1)],
        "why": [size[k] + reasons.explain(points.iloc[k], f0.iloc[k], _friends(x, t0[k], j[k]), long[k]) for k in range(len(j))],
        "why_closed": [why_closed(long[k], was.iloc[k], now.iloc[k], f1.iloc[k], _friends(x, t1[k], j[k]), rules, still[k], bad[k])
                       if done[k] else "" for k in range(len(j))],
        "bad_news": np.array(bad) != ""})
    return pd.concat([d, after, points.add_prefix("g:").astype(np.float32)], axis=1).sort_values(["opened", "rank"]).reset_index(drop=True)


def pieces(m, weights: np.ndarray, equity: np.ndarray, start: int, cuts: list[int]) -> pd.DataFrame:
    """The gain of every position, cut into months and at the rows `cuts`, as fractions of the starting capital.
    With a savings plan more money is at work later, so every month counts differently."""
    _, gain, _ = _book(m, weights, equity, start)
    j, a, b = runs(weights)
    n = len(weights)
    month = m.days[start:start + n].to_period("M")
    edges = sorted({0, n, *(np.flatnonzero(month[1:] != month[:-1]) + 1).tolist(), *(c for c in cuts if 0 < c < n)})
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        k = np.flatnonzero((a < hi) & (b > lo))
        p, q = np.maximum(a[k], lo), np.minimum(b[k], hi)
        out.append(pd.DataFrame({"symbol": np.array(m.ids)[j[k]], "opened": m.days[start + a[k]], "since": m.days[start + p],
                                 "gain": gain[q, j[k]] - gain[p, j[k]]}))
    return pd.concat(out, ignore_index=True)


def portfolio(x, weights: np.ndarray, daily: pd.DataFrame, start: int, rules: Rules, done: pd.DataFrame, ends: list[int]) -> pd.DataFrame:
    """Everything the account held after the days in the rows `ends`, valued at the next opening.

    `done` is the result of trades(). Amounts are fractions of the starting capital and add up to the
    value of the account: shares sold short are a debt, the money from their sale is part of the cash.
    """
    m, out = x.m, []
    price, gain, worth = _book(m, weights, daily["equity"].to_numpy(), start)
    index = m.bench["ao"].to_numpy(np.float64)[start:]
    for k in ends:
        j, a, b = runs(weights[:k + 1])
        j, a = j[b == k + 1], a[b == k + 1]                  # still held
        d = pd.DataFrame({"symbol": np.array(m.ids)[j], "opened": m.days[start + a],
                          "value": weights[k, j] * worth[k] * price[k + 1, j] / price[k, j],
                          "gain": gain[k + 1, j] - gain[a, j], "move": price[k + 1, j] / price[a, j] - 1})
        d = d.merge(done[["symbol", "opened", "name", "sector", "long", "why"]], on=["symbol", "opened"], how="left")
        d["kind"] = np.where(d.pop("long"), "Kauf", "Leerverkauf")
        d["acts_like"] = d["value"]
        i = index[k + 1] / index[k] - 1
        plain = daily["x1"].iloc[k] * worth[k] * (1 + i)
        levered = daily["x2"].iloc[k] / rules.lever * worth[k] * max(1 + rules.lever * i, 0.0)
        side = {e.name: v for e in getattr(rules, "extras", ()) if e.key in daily                      # gold and Bitcoin
                for v in [(daily[f"{e.key}_size"] + daily[e.key]).iloc[k] * worth[k]] if v}
        rest = pd.DataFrame({"kind": ["ETF", "ETF", *side, "Bargeld"],
                             "value": [plain, levered, *side.values(), worth[k + 1] - d["value"].sum() - plain - levered - sum(side.values())],
                             "name": [nasdaq.etf(rules), f"{nasdaq.etf(rules)} mit {rules.lever:.0f}-fachem Hebel", *side, "Bargeld"],
                             "acts_like": [plain, levered * rules.lever, *side.values(), 0.0]})
        out.append(pd.concat([d, rest]).assign(date=daily.index[k]))
    return pd.concat(out, ignore_index=True)


def forecast_check(x, r: Ranking, score: np.ndarray, start: int) -> pd.DataFrame:
    """Did shares with a good forecast do better? Ten equal groups per day, from the worst to the best,
    with the return of the next 40 days compared to shares of the same sector and market risk."""
    said = r.alpha(x.ivol, HORIZON)
    came = panel.neutral(panel.forward_returns(x.m, HORIZON), x.beta, x.m.sector, x.ok)
    rows = []
    for t in range(start, x.m.shape[0]):
        k = np.flatnonzero(x.ok[t] & np.isfinite(score[t]) & np.isfinite(came[t]) & np.isfinite(said[t]))
        if len(k) < 50 * GROUPS:
            continue
        g = np.empty(len(k), int)
        g[np.argsort(score[t, k], kind="stable")] = np.arange(len(k)) * GROUPS // len(k)
        n = np.bincount(g, minlength=GROUPS)
        rows += [(x.m.days[t], q + 1, a, b) for q, (a, b) in enumerate(zip(np.bincount(g, said[t, k]) / n, np.bincount(g, came[t, k]) / n))]
    d = pd.DataFrame(rows, columns=["date", "group", "forecast", "real"])
    return d.groupby([d["date"].dt.year.rename("year"), "group"], as_index=False)[["forecast", "real"]].mean().merge(
        d.groupby(d["date"].dt.year.rename("year"))["date"].nunique().rename("days").reset_index())
