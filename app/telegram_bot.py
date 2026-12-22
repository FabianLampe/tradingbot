"""Telegram: antwortet auf Fragen zum Bot.

    python -m app.telegram_bot

Befehle: /heute  /depot  /konto  /hilfe
Einrichten: bei @BotFather mit /newbot einen Bot anlegen, dessen Token und die eigene
Chat-Nummer in .env eintragen (TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID). Die täglichen
Nachrichten verschickt der Zeitplaner selbst, dafür muss dieses Programm nicht laufen.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.german import euro  # noqa: E402
from src.portfolio import strategies  # noqa: E402
from src.portfolio.strategies import Strategy  # noqa: E402
from src.runtime import daily, notify, paper  # noqa: E402

HELP = "/heute  Orders für die nächste Eröffnung\n/depot  was der Bot gerade hält\n/konto  Stand und Ergebnis"


def today(s: Strategy) -> str:
    plan = daily.last_plan(s)
    return notify.orders_text(s, plan, most=40) if plan else f"{s.name}: Noch kein Plan vorhanden. Erst den Morgenlauf starten."


def holdings(s: Strategy) -> str:
    now = paper.load_state(s.account)
    if not now.positions:
        return f"{s.name}: Das Übungskonto hält noch nichts."
    rows = sorted(now.positions.items(), key=lambda kv: -abs(kv[1]))
    return "\n".join([f"{s.name}, Stand {now.day}"] + [
        f"{'Kauf' if v > 0 else 'Leer'}  {notify.LABEL.get(k, k)}  {euro(abs(v))}" for k, v in rows])


def both(text) -> str:
    return "\n\n".join(text(s) for s in strategies.ALL)


def main() -> None:
    if not notify.configured():
        sys.exit("TELEGRAM_BOT_TOKEN und TELEGRAM_CHAT_ID fehlen in .env")
    from telegram import Update
    from telegram.ext import Application, CommandHandler, ContextTypes

    owner = str(os.environ["TELEGRAM_CHAT_ID"])
    app = Application.builder().token(os.environ["TELEGRAM_BOT_TOKEN"]).build()

    def answer(make):
        async def handler(update: Update, _: ContextTypes.DEFAULT_TYPE) -> None:
            if str(update.effective_chat.id) == owner:          # strangers get no answer
                await update.message.reply_text(make()[:4000])
        return handler

    for name, make in {"heute": lambda: both(today), "depot": lambda: both(holdings), "konto": lambda: both(notify.account_text),
                       "hilfe": lambda: HELP, "start": lambda: HELP}.items():
        app.add_handler(CommandHandler(name, answer(make)))
    print("Telegram-Bot läuft (Strg+C beendet ihn)")
    app.run_polling()


if __name__ == "__main__":
    main()
