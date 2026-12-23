"""Short messages to the phone via Telegram (only if a bot token is set in .env)."""
from __future__ import annotations

import os

import pandas as pd
import requests

import config  # noqa: F401  (loads .env)
from src.explain import losses
from src.german import euro, percent
from src.portfolio.strategies import Strategy
from src.runtime import paper
from src.runtime.daily import labels


def configured() -> bool:
    return bool(os.getenv("TELEGRAM_BOT_TOKEN") and os.getenv("TELEGRAM_CHAT_ID"))


def send(text: str) -> bool:
    if not configured():
        return False
    try:
        r = requests.post(f"https://api.telegram.org/bot{os.environ['TELEGRAM_BOT_TOKEN']}/sendMessage", timeout=20,
                          json={"chat_id": os.environ["TELEGRAM_CHAT_ID"], "text": text[:4000]})
        return r.ok
    except requests.RequestException:
        return False


def orders_text(s: Strategy, plan: dict, most: int = 12) -> str:
    o = paper.open_orders(s.account)
    day = pd.Timestamp(plan["trade_day"])
    head = f"{s.name}: Plan für die Eröffnung am {day:%d.%m.%Y}" + (" (vorläufig)" if plan["provisional"] else "")
    if o.empty:
        return head + "\nKeine Orders nötig, alles bleibt wie es ist."
    lines = [head, f"{len(o)} Orders, Marktrisiko {plan['market'].get('beta', 0):.2f}-fach".replace(".", ",")]
    called = labels(s)
    for r in o.head(most).itertuples():
        lines.append(f"{r.action}: {called.get(r.symbol, r.symbol)} {euro(abs(r.value))}")
    if len(o) > most:
        lines.append(f"… und {len(o) - most} weitere im Dashboard")
    lines += [f"⚠️ {w}" for w in plan.get("warnings", [])]
    return "\n".join(lines)


def account_text(s: Strategy) -> str:
    a = paper.table("account", s.account)
    if a.empty:
        return f"{s.name}: Das Übungskonto hat noch keinen abgerechneten Tag."
    r = a.iloc[-1]
    start = a["equity"].iloc[0] / (1 + a["ret"].iloc[0])
    today = losses.settled(s.account).iloc[-1]
    parts = [("Käufe", losses.LONG), ("Leerverkäufe", losses.SHORT), *((name, name) for name in losses.BESIDE.values()), ("Index", losses.INDEX)]
    won = [f"{name} {euro(today[part], True)}" for name, part in parts if part in today]
    return "\n".join([
        f"{s.name} am {pd.Timestamp(r['day']):%d.%m.%Y}: {euro(r['equity'])} ({percent(r['ret'])} heute)",
        f"Seit Start {percent(r['equity'] / start - 1)}, S&P 500 {percent(r['benchmark'] - 1)}",
        "Heute: " + ", ".join([*won, f"Kosten {euro(-(r['cost'] + r['financing']), True)}"])])
