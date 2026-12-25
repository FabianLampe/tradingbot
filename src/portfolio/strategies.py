"""The ways to bet on the ranking, each with its own rules, paper account and backtest.

  Bot             many small positions, long and short        config/bot.yaml
  Volles Risiko   few big bets, up to all money in one share  config/risiko.yaml
  Bot mit Gold    like Bot, more market risk, gold on credit  config/gold.yaml
  Langfristig     shares for months, sold on bad news         config/langfristig.yaml
  Nasdaq-Bot      like Bot mit Gold, but Nasdaq-100, Bitcoin
                  and a ranking that hears the short sellers  config/nasdaq.yaml
  Bot mit Analyst like Bot, but its ranking also hears what
                  the own analyst expects after a press
                  release (src/runtime/record.py)             config/analyst.yaml

The last one exists only if the analyst has passed its one exam and the exam says that an account is worth it. This was
decided on 2026-12-25, before the result was known, see src/model/press_exam.py.

And a guest for comparison, whose orders are written by the language model Claude Sonnet (src/runtime/guest.py):

  Sonnet          whatever it likes, within limits            config/sonnet.yaml

Everything that depends on the strategy is asked from here, so that they can never mix.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import config


@dataclass(frozen=True)
class Strategy:
    name: str                       # on the screen and in the tables of the backtest
    config: Path                    # rules and costs
    account: Path                   # database of the paper account
    plan: str                       # today's decision, file in data/live
    share: str                      # column of the ranking: part of the account in each company
    results: str                    # folder of the backtest inside data/results
    # The one run that saw the untouched year for the first time (rules frozen before).
    first_look: dict[str, float] = field(default_factory=dict, hash=False)
    ranking: str = "ranking.parquet"     # the ranking it follows, file in data/live


BOT = Strategy("Bot", config.CONFIG_DIR / "bot.yaml", config.JOURNAL_DIR / "paper.sqlite", "today.json", "weight", ".",
               # 22 Dec 2026. Afterwards five data errors were corrected (listed in ERGEBNISSE.md), the rules stayed the same.
               {"Bot": 0.0677, "S&P 500": 0.0933})
RISK = Strategy("Volles Risiko", config.CONFIG_DIR / "risiko.yaml", config.JOURNAL_DIR / "paper_risiko.sqlite", "today_risiko.json",
                "weight_risiko", "risiko",
                # 22 Dec 2026, output in data/results_schlusstest_risiko_2026-12-22. New to that year were only the rules
                # for the bets: the ranking had been looked at there before, with the strategy above.
                {"Volles Risiko": 0.2111, "S&P 500": 0.0933})
GOLD = Strategy("Bot mit Gold", config.CONFIG_DIR / "gold.yaml", config.JOURNAL_DIR / "paper_gold.sqlite", "today_gold.json",
                "weight_gold", "gold", {"Bot mit Gold": 0.1428, "S&P 500": 0.0929})
HOLD = Strategy("Langfristig", config.CONFIG_DIR / "langfristig.yaml", config.JOURNAL_DIR / "paper_langfristig.sqlite",
                "today_langfristig.json", "weight_langfristig", "langfristig",
                # 22 Dec 2026, output in data/results_schlusstest_langfristig_2026-12-22. Afterwards headlines about another
                # company were sorted out, the numbers in the rules stayed the same.
                {"Langfristig": 0.2100, "S&P 500": 0.0929})
NASDAQ = Strategy("Nasdaq-Bot", config.CONFIG_DIR / "nasdaq.yaml", config.JOURNAL_DIR / "paper_nasdaq.sqlite", "today_nasdaq.json",
                  "weight_nasdaq", "nasdaq",
                  # 23 Dec 2026, output in data/results_schlusstest_nasdaq_2026-12-23. New to that year were only the index,
                  # the short sellers and Bitcoin.
                  {"Nasdaq-Bot": 0.0683, "S&P 500": 0.0933}, ranking="ranking_nasdaq.parquet")
ANALYST = Strategy("Bot mit Analyst", config.CONFIG_DIR / "analyst.yaml", config.JOURNAL_DIR / "paper_analyst.sqlite", "today_analyst.json",
                   "weight_analyst", "bot_mit_analyst", ranking="ranking_analyst.parquet")
ALWAYS = (BOT, RISK, GOLD, HOLD, NASDAQ)
EXAM = config.DATA_DIR / "results" / "analyst" / "hidden.json"
SONNET = Strategy("Sonnet", config.CONFIG_DIR / "sonnet.yaml", config.JOURNAL_DIR / "paper_sonnet.sqlite", "today_sonnet.json",
                  "weight_sonnet", "sonnet")
GUESTS = (SONNET,)                  # booked every evening like the others, but the bot never plans for them


def worth_an_account() -> bool:
    """Has the exam of the analyst said so? Without a result: no. The other accounts never depend on this file."""
    try:
        return json.loads(EXAM.read_text(encoding="utf-8")).get("worth_an_account") is True
    except (OSError, ValueError):
        return False


ALL = (*ALWAYS, ANALYST) if worth_an_account() else ALWAYS


def update() -> None:
    """Look again whether the exam is over. For the dashboard, which runs for days."""
    global ALL
    if ANALYST not in ALL and worth_an_account():
        ALL = (*ALL, ANALYST)


def accounts() -> tuple[Strategy, ...]:
    """Everybody who has a paper account."""
    return ALL + GUESTS
