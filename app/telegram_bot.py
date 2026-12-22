"""Telegram: antwortet auf Fragen zum Bot.

    python -m app.telegram_bot

Befehle: /heute  /depot  /konto  /hilfe
Einrichten: bei @BotFather mit /newbot einen Bot anlegen, dessen Token und die eigene
Chat-Nummer in .env eintragen (TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID). Die täglichen
Nachrichten verschickt der Zeitplaner selbst, dafür muss dieses Programm nicht laufen.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.german import euro  # noqa: E402
from src.runtime import notify, paper  # noqa: E402
from src.runtime.daily import LIVE  # noqa: E402

HELP = "/heute  Orders für die nächste Eröffnung\n/depot  was der Bot gerade hält\n/konto  Stand und Ergebnis"


def today() -> str:
    f = LIVE / "today.json"
    if not f.exists():
        return "Noch kein Plan vorhanden. Erst den Morgenlauf starten."
    return notify.orders_text(json.loads(f.read_text(encoding="utf-8")), most=40)


def holdings() -> str:
    s = paper.load_state()
    if not s.positions:
        return "Das Übungskonto hält noch nichts."
    rows = sorted(s.positions.items(), key=lambda kv: -abs(kv[1]))
    return "\n".join([f"Stand {s.day}"] + [
        f"{'Kauf' if v > 0 else 'Leer'}  {notify.LABEL.get(k, k)}  {euro(abs(v))}" for k, v in rows])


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

    for name, make in {"heute": today, "depot": holdings, "konto": notify.account_text,
                       "hilfe": lambda: HELP, "start": lambda: HELP}.items():
        app.add_handler(CommandHandler(name, answer(make)))
    print("Telegram-Bot läuft (Strg+C beendet ihn)")
    app.run_polling()


if __name__ == "__main__":
    main()
