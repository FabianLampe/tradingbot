"""Reads the files in config/, one per strategy: the places for everything a user may want to change."""
from __future__ import annotations

from dataclasses import dataclass

import yaml

import config
from src.portfolio.builder import Costs
from src.portfolio.nasdaq import Rules

PATH = config.CONFIG_DIR / "bot.yaml"
INDEX = {"sp500": "SPY", "nasdaq": "QQQ"}       # name in the file -> ETF whose price stands for the index


@dataclass
class Settings:
    rules: Rules
    costs: Costs
    weekday: int | None
    start_capital: float


def load(path=PATH) -> Settings:
    c = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    d = Rules()
    names = int(c.get("shares_per_side", d.names))
    rules = Rules(
        dial=float(c.get("risk_level", d.dial)), names=names,
        leave=float(c["keep_until_rank"]) / names if c.get("keep_until_rank") else d.leave,
        bet=float(c.get("bet_size", d.bet)), credit=float(c.get("max_credit", d.credit)),
        long_min=float(c.get("min_share_of_picks", d.long_min)),
        long_book=float(c.get("max_share_of_picks", d.long_book)),
        short_book=float(c.get("max_short", d.short_book)), short_risk=float(c.get("short_risk", d.short_risk)),
        lever=float(c.get("etf_lever", d.lever)), max_beta=float(c.get("max_market_risk", d.max_beta)),
        analyst=float(c.get("analyst", d.analyst)), gold=float(c.get("gold_risk", d.gold)), gold_most=float(c.get("max_gold", d.gold_most)),
        own=float(c.get("long_term", d.own)), keep=float(c.get("keep_until", d.keep)),
        strict=float(c.get("after_bad_news", d.strict)), pause=int(c.get("pause_days", d.pause)),
        most=float(c.get("max_winner", d.most)),
        index=INDEX.get(str(c.get("index", "sp500")).lower(), ""), sellers=float(c.get("short_interest", d.sellers)),
        crowded=float(c.get("max_short_interest", d.crowded)), borrow=float(c.get("borrow_fee", d.borrow)), coin=float(c.get("bitcoin_risk", d.coin)),
        coin_most=float(c.get("max_bitcoin", d.coin_most)))
    rate = float(c.get("cfd_interest", 0.03))
    if not 0.0 <= rules.dial <= 3.0 or not 0.0 <= rules.max_beta <= 3.0:
        raise ValueError("risk_level und max_market_risk müssen zwischen 0 und 3 liegen")
    if not 0.0 <= rules.gold <= 0.2 or not 0.0 <= rules.gold_most <= 2.0:
        raise ValueError("gold_risk muss zwischen 0 und 0.2 liegen, max_gold zwischen 0 und 2")
    if not 0.0 <= rules.coin <= 0.2 or not 0.0 <= rules.coin_most <= 1.0:
        raise ValueError("bitcoin_risk muss zwischen 0 und 0.2 liegen, max_bitcoin zwischen 0 und 1")
    if not rules.index:
        raise ValueError("index muss sp500 oder nasdaq sein")
    if not 0.0 <= rules.sellers <= 1.0 or not 0.0 <= rules.borrow <= 2.0 or not rules.crowded > 0.0:
        raise ValueError("short_interest muss zwischen 0 und 1 liegen, borrow_fee zwischen 0 und 2, max_short_interest über 0")
    if not 0.0 <= rules.analyst <= 1.0:
        raise ValueError("analyst muss zwischen 0 und 1 liegen")
    if rules.lever not in (2.0, 3.0):
        raise ValueError("etf_lever muss 2 oder 3 sein")
    if not 0.0 <= rules.long_min <= rules.long_book <= 1.0:
        raise ValueError("min_share_of_picks darf nicht größer als max_share_of_picks sein")
    if not 0.0 <= rules.bet <= 1.0 or not 0.0 <= rules.credit <= 2.0:
        raise ValueError("bet_size muss zwischen 0 und 1 liegen, max_credit zwischen 0 und 2")
    if not 0.0 <= rules.own <= 1.0 or not 0.0 < rules.strict <= 1.0 or not 0.0 < rules.keep <= 1.0 or rules.most < 1.0:
        raise ValueError("long_term, keep_until und after_bad_news müssen zwischen 0 und 1 liegen, max_winner ab 1")
    weekday = c.get("trade_weekday")
    return Settings(rules, Costs(fin_long=rate, fin_short=rate, spread_mult=float(c.get("cost_factor", 1.0))),
                    None if weekday is None else int(weekday), float(c.get("start_capital", 1000)))
