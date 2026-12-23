"""Paper account: trades the plan with play money at real prices and real costs.

This is the only test that cannot be fooled by hindsight. Orders are written down
before the opening auction and filled at the official opening price of that day,
minus spread, slippage and overnight interest, exactly as in the simulator.

Values are kept in account currency per position. Shares and ETFs are paid for
with own cash; short positions are CFDs whose gains and losses are settled daily.
Gold and Bitcoin are bought completely on credit (see src/portfolio/extras.py) and count among the purchases.

Every strategy has its own account. That is why no function has a default for `path`.
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.portfolio.builder import Costs, Rules

CORE, LEVERED = "INDEX", "INDEX_HEBEL"          # ETF on the index of the strategy, usually the S&P 500, and its leveraged version
START_CASH = 1000.0
STALE_DAYS = 5                                  # no quote for a week: paid out at the last price

SCHEMA = """
CREATE TABLE IF NOT EXISTS account (
    day TEXT PRIMARY KEY, equity REAL NOT NULL, ret REAL, cost REAL, financing REAL,
    pnl_long REAL, pnl_short REAL, pnl_core REAL, long REAL, short REAL, core REAL,
    benchmark REAL, positions_json TEXT NOT NULL, marks_json TEXT NOT NULL DEFAULT '{}');
CREATE TABLE IF NOT EXISTS orders (
    id INTEGER PRIMARY KEY AUTOINCREMENT, trade_day TEXT NOT NULL, symbol TEXT NOT NULL,
    action TEXT NOT NULL, value REAL NOT NULL, ref_day TEXT, ref_price REAL, shares REAL, reason TEXT,
    decided_at TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'offen',
    fill_price REAL, fill_value REAL, cost REAL);
CREATE INDEX IF NOT EXISTS idx_orders_day ON orders(trade_day);
CREATE TABLE IF NOT EXISTS trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT, symbol TEXT NOT NULL, side TEXT NOT NULL,
    opened TEXT NOT NULL, closed TEXT, invested REAL NOT NULL, pnl REAL NOT NULL DEFAULT 0, reason TEXT);
CREATE TABLE IF NOT EXISTS opinions (
    day TEXT NOT NULL, symbol TEXT NOT NULL, score REAL, kind TEXT, text TEXT, model TEXT,
    PRIMARY KEY(day, symbol));
"""


@dataclass
class State:
    day: str | None                              # last settled trading day
    equity: float
    positions: dict[str, float] = field(default_factory=dict)      # symbol -> value (short < 0)
    benchmark: float = 1.0                       # value of 1.0 held in the S&P 500 since the start
    marks: dict[str, str] = field(default_factory=dict)            # symbol -> day of the price behind its value

    def weights(self) -> dict[str, float]:
        return {s: v / self.equity for s, v in self.positions.items()}


@dataclass
class Quote:
    """Adjusted prices of one share around a trading day."""
    prev: float
    open: float
    close: float
    adv: float = 0.0


@contextmanager
def connect(path: Path):
    con = sqlite3.connect(str(path))
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    try:
        yield con
        con.commit()
    finally:
        con.close()


def load_state(path: Path, start_capital: float = START_CASH) -> State:
    with connect(path) as c:
        r = c.execute("SELECT * FROM account ORDER BY day DESC LIMIT 1").fetchone()
    if r is None:
        return State(None, start_capital)
    return State(r["day"], r["equity"], json.loads(r["positions_json"]), r["benchmark"], json.loads(r["marks_json"]))


def place_orders(trade_day: str, orders: list[dict], decided_at: str, path: Path) -> None:
    """Replace the open orders by a new decision. Orders of an earlier day have
    already reached their auction; they must be settled and can never be replaced."""
    with connect(path) as c:
        busy = c.execute("SELECT MIN(trade_day) FROM orders WHERE status = 'offen' AND trade_day < ?",
                         (trade_day,)).fetchone()[0]
        if busy:
            raise RuntimeError(f"Orders vom {busy} sind noch nicht abgerechnet")
        c.execute("DELETE FROM orders WHERE status = 'offen'")
        c.executemany(
            "INSERT INTO orders (trade_day, symbol, action, value, ref_day, ref_price, shares, reason, decided_at)"
            " VALUES (:trade_day, :symbol, :action, :value, :ref_day, :ref_price, :shares, :reason, :decided_at)",
            [{"ref_day": None, "ref_price": None, "shares": None, "reason": "", **o, "trade_day": trade_day,
              "decided_at": decided_at} for o in orders])


def settle_day(state: State, day: str, orders: list[dict], quotes: dict[str, Quote], index: Quote, rf: float,
               nights: int, costs: Costs, rules: Rules, stale: set[str] = frozenset(), bench: Quote | None = None,
               fees: dict[str, float] | None = None) -> tuple[State, dict, list[dict]]:
    """One trading day: overnight move, orders at the open, move until the close.

    `orders` hold signed values at the previous close (+ buy, - sell).
    `stale`  shares without a quote for days; they are paid out at the last price.
    `bench`  the S&P 500, if the index part of the account follows another index than this one.
    `fees`   yearly fee for borrowing a share that is sold short, for accounts that pay one.
    """
    pos = dict(state.positions)
    beside = {e.symbol: e for e in getattr(rules, "extras", ())}
    bench = bench or index
    equity = state.equity
    pnl = {"long": 0.0, "short": 0.0, "core": 0.0}
    moves: dict[str, float] = {}

    def ratio(s: str, a: str, b: str) -> float:
        if s in (CORE, LEVERED):
            r = getattr(index, b) / getattr(index, a) - 1
            return max(1 + r * (rules.lever if s == LEVERED else 1.0), 0.0)
        q = quotes.get(s)
        if q is None or not np.isfinite(getattr(q, a)) or not np.isfinite(getattr(q, b)) or getattr(q, a) <= 0:
            return 1.0
        return getattr(q, b) / getattr(q, a)

    def move(a: str, b: str) -> None:
        nonlocal equity
        for s, v in pos.items():
            d = v * (ratio(s, a, b) - 1)
            pos[s] = v + d
            equity += d
            moves[s] = moves.get(s, 0.0) + d
            pnl["core" if s in (CORE, LEVERED) else "long" if v > 0 else "short"] += d

    # 1. the night(s) before: interest on what is held, then the opening gap
    side = {s: pos[s] for s in beside if s in pos}
    long = sum(v for s, v in pos.items() if v > 0 and s not in (CORE, LEVERED, *beside))
    short = -sum(v for v in pos.values() if v < 0)
    c1, c3 = pos.get(CORE, 0.0), pos.get(LEVERED, 0.0)
    need = c1 + c3 + long + rules.reserve * short + sum(beside[s].reserve * v for s, v in side.items())
    credit = max(0.0, (need - equity) / (1 - rules.reserve)) + sum(side.values())
    fin = ((rf + costs.fin_long) * credit - (rf - costs.fin_short) * short + costs.etf_fee * c1
           + costs.lever_cost(rules.lever, rf) * rules.lever * c3 + sum(beside[s].rate * v for s, v in side.items())
           - sum(v * (fees or {}).get(s, 0.0) for s, v in pos.items() if v < 0)) * nights / 365.0
    move("prev", "open")
    equity -= fin
    at_open = equity
    # 2. orders at the opening auction
    fills, total_cost = [], 0.0
    for o in orders:
        s = o["symbol"]
        if s not in (CORE, LEVERED):
            q = quotes.get(s)
            if q is None or not np.isfinite(q.open) or q.open <= 0 or not np.isfinite(q.prev) or q.prev <= 0:
                fills.append({**o, "status": "nicht ausgeführt", "fill_value": 0.0, "cost": 0.0, "fill_price": None})
                continue
        value = o["value"] * ratio(s, "prev", "open")
        fee = beside[s].fee if s in beside else None
        bps = costs.index_bps * 1e-4 * costs.spread_mult if s in (CORE, LEVERED) \
            else float(costs.one_way(np.array([quotes[s].adv]))[0]) if fee is None else fee * costs.spread_mult
        cost = abs(value) * bps
        old = pos.get(s, 0.0)
        new = 0.0 if abs(old + value) < 0.01 else old + value
        pos[s] = new
        total_cost += cost
        price = o.get("ref_price")
        fills.append({**o, "status": "ausgeführt", "fill_value": value, "cost": cost,
                      "put_in": max(abs(new) - (abs(old) if old * new > 0 else 0.0), 0.0),
                      "fill_price": price * ratio(s, "prev", "open") if price else None})
    equity -= total_cost
    # 3. from the open to the close
    move("open", "close")
    pos = {s: v for s, v in pos.items() if v != 0.0 and s not in stale}
    ret = equity / state.equity - 1
    row = {"day": day, "equity": equity, "at_open": at_open, "ret": ret, "cost": total_cost, "financing": fin,
           "pnl_long": pnl["long"], "pnl_short": pnl["short"], "pnl_core": pnl["core"],
           "long": sum(v for s, v in pos.items() if v > 0 and s not in (CORE, LEVERED)) / equity,
           "short": -sum(v for v in pos.values() if v < 0) / equity,
           "core": (pos.get(CORE, 0.0) + rules.lever * pos.get(LEVERED, 0.0)) / equity, "moves": moves}
    first = state.day is None
    compared = state.benchmark * (bench.close / bench.open if first else bench.close / bench.prev)
    marks = {s: day if s in (CORE, LEVERED) or (s in quotes and np.isfinite(quotes[s].close))
             else state.marks.get(s, day) for s in pos}
    return State(day, equity, pos, compared, marks), row, fills


def book(state: State, row: dict, fills: list[dict], path: Path) -> None:
    """Write the settled day, its fills and the running result of every position."""
    with connect(path) as c:
        c.execute("INSERT OR REPLACE INTO account VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                  (row["day"], row["equity"], row["ret"], row["cost"], row["financing"], row["pnl_long"],
                   row["pnl_short"], row["pnl_core"], row["long"], row["short"], row["core"], state.benchmark,
                   json.dumps(state.positions), json.dumps(state.marks)))
        for f in fills:
            c.execute("UPDATE orders SET status = ?, fill_price = ?, fill_value = ?, cost = ? WHERE id = ?",
                      (f["status"], f["fill_price"], f["fill_value"], f["cost"], f["id"]))
        done = {f["symbol"]: f for f in fills if f["status"] == "ausgeführt"}
        opened = {r["symbol"]: dict(r) for r in c.execute("SELECT * FROM trades WHERE closed IS NULL")}
        for s in set(row["moves"]) | set(done) | set(opened):
            now = state.positions.get(s, 0.0)
            side = "kauf" if (now or (done.get(s) or {}).get("value", 0)) > 0 else "leer"
            t = opened.get(s)
            cost = (done.get(s) or {}).get("cost") or 0.0
            put_in = (done.get(s) or {}).get("put_in") or 0.0              # what was paid for it at the opening price
            gain = row["moves"].get(s, 0.0) - cost
            if t and now and (t["side"] == "kauf") != (now > 0):          # turned from long to short
                c.execute("UPDATE trades SET closed = ?, pnl = pnl + ? WHERE id = ?", (row["day"], gain, t["id"]))
                t, gain = None, 0.0
            if t is None and now:
                c.execute("INSERT INTO trades (symbol, side, opened, invested, pnl, reason) VALUES (?,?,?,?,?,?)",
                          (s, side, row["day"], put_in or abs(now), gain, (done.get(s) or {}).get("reason", "")))
            elif t is not None:
                c.execute("UPDATE trades SET pnl = pnl + ?, invested = invested + ?, closed = ? WHERE id = ?",
                          (gain, put_in, None if now else row["day"], t["id"]))


def _read(sql: str, path: Path) -> pd.DataFrame:
    """Numbers stay numbers, also on a day without a single price or number of shares."""
    with connect(path) as c:
        d = pd.read_sql_query(sql, c)
    return d.astype({x: float for x in ("ref_price", "shares") if x in d})


def open_orders(path: Path) -> pd.DataFrame:
    return _read("SELECT * FROM orders WHERE status = 'offen' ORDER BY ABS(value) DESC", path)


def planned(path: Path, start_capital: float = START_CASH) -> dict[str, float]:
    """Part of the account in every position once the open orders are filled."""
    s = load_state(path, start_capital)
    value = dict(s.positions)
    for o in open_orders(path).itertuples():
        value[o.symbol] = value.get(o.symbol, 0.0) + o.value
    return {x: v / s.equity for x, v in value.items() if abs(v) >= 0.01}


def symbols(path: Path) -> set[str]:
    """Shares the account holds or is about to trade."""
    return (set(load_state(path).positions) | set(open_orders(path)["symbol"])) - {CORE, LEVERED}


def in_order(moves: dict[str, str]) -> list[tuple[str, str]]:
    """Renames in an order in which nobody takes a ticker before its earlier owner has left it."""
    todo, out = dict(moves), []
    while todo:
        old = next((s for s, t in todo.items() if t not in todo), next(iter(todo)))
        out.append((old, todo.pop(old)))
    return out


def rename(moves: dict[str, str], path: Path) -> None:
    """A company got a new ticker: positions, open orders and running trades go on under the new one."""
    if not moves:
        return
    with connect(path) as c:
        r = c.execute("SELECT day, positions_json, marks_json FROM account ORDER BY day DESC LIMIT 1").fetchone()
        if r is not None:
            held, marks = json.loads(r["positions_json"]), json.loads(r["marks_json"])
            for old, new in in_order(moves):
                if old in held:
                    held[new] = held.pop(old) + held.get(new, 0.0)
                if old in marks:
                    marks[new] = max(marks.pop(old), marks.get(new, ""))
            c.execute("UPDATE account SET positions_json = ?, marks_json = ? WHERE day = ?",
                      (json.dumps(held), json.dumps(marks), r["day"]))
        for old, new in in_order(moves):
            c.execute("UPDATE orders SET symbol = ? WHERE symbol = ? AND status = 'offen'", (new, old))
            c.execute("UPDATE trades SET symbol = ? WHERE symbol = ? AND closed IS NULL", (new, old))
            c.execute("UPDATE OR IGNORE opinions SET symbol = ? WHERE symbol = ?", (new, old))


def table(name: str, path: Path) -> pd.DataFrame:
    if name not in ("account", "orders", "trades", "opinions"):
        raise ValueError(name)
    return _read(f"SELECT * FROM {name}", path)
