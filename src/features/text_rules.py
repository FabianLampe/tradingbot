"""Plain keyword rules that recognise typical events in a headline.

They complement the language model: a rule can say *what* happened (upgrade,
price target raised, estimates beaten, lawsuit ...), which also makes the
decisions of the bot explainable. Matches are stored as one bit per rule.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

_UP = r"rais|hik|lift|boost|increas|upp"
_DN = r"cut|lower|trim|slash|reduc|decreas"
_NUM = r"(?:estimate\w*|expectation\w*|eps|earnings|revenue\w*|sales|profit\w*|forecast\w*|views|street|q[1-4])"
_REP = r"(?:earnings|eps|revenue\w*|sales|q[1-4])"
_BEAT = r"(?:beat|beats|top|tops|topped|exceed\w*|surpass\w*|crush\w*)"
_MISS = r"(?:miss|misses|missed|lag|lags|trail\w*|falls? short)"
_PT = r"(?:price target|target price|pt|target)"
_VIEW = r"(?:guidance|outlook|forecast|view)"

PATTERNS: dict[str, str] = {
    "upgrade": r"\bupgrad\w+\b|\b(?:initiat|start|assum|resum)\w* .{0,40}\b(?:buy|overweight|outperform)\b",
    "downgrade": r"\bdowngrad\w+\b|\bcut to (?:sell|hold|neutral|under\w+|equal)",
    "target_up": rf"\b(?:{_UP})\w*\b.{{0,40}}\b{_PT}\b|\b{_PT}\b.{{0,25}}\b(?:{_UP})\w*",
    "target_down": rf"\b(?:{_DN})\w*\b.{{0,40}}\b{_PT}\b|\b{_PT}\b.{{0,25}}\b(?:{_DN})\w*",
    "beat": rf"\b{_BEAT}\b.{{0,50}}\b{_NUM}\b|\b{_REP}\b.{{0,40}}\b{_BEAT}\b",
    "miss": rf"\b{_MISS}\b.{{0,50}}\b{_NUM}\b|\b{_REP}\b.{{0,40}}\b{_MISS}\b",
    "guide_up": rf"\b(?:{_UP})\w*\b.{{0,40}}\b{_VIEW}\b",
    "guide_down": rf"\b(?:{_DN}|withdraw)\w*\b.{{0,40}}\b{_VIEW}\b|\bprofit warning\b",
    "legal": r"\b(?:lawsuit|sued|sues|probe|investigat\w+|subpoena|fraud|settle\w*|fined|recall\w*|antitrust|class action)\b",
    "deal": r"\b(?:acquir\w+|acquisition|merger|merge|takeover|buyout|spin-?off|stake)\b",
    "payout": r"\b(?:buyback\w*|repurchas\w+|dividend\w*)\b",
}

# "... Price Target on Monster to $52 From $95": the verb ("adjusts") says nothing, only the numbers do.
_MONEY = r"(?:[a-z]{1,3})?[$€£]\s?"
_NUMBER = r"[0-9][0-9,]*(?:\.[0-9]+)?"
_ABOUT_TARGET = r"price target|target price|price objective|\bpt\b"
_CLEAR_TARGET = _ABOUT_TARGET + r"|\btarget (?:to|at|of|from) [$€£]"      # "Target raises wages" is about the shop
_MOVES = [rf"{_MONEY}(?P<new>{_NUMBER})\s*[(,]?\s*(?:from|vs\.?)\s*{_MONEY}(?P<old>{_NUMBER})",
          rf"\bfrom\s*{_MONEY}(?P<old>{_NUMBER})\s*to\s*{_MONEY}(?P<new>{_NUMBER})"]

LABELS_DE = {
    "upgrade": "Hochstufung", "downgrade": "Abstufung", "target_up": "Kursziel erhöht",
    "target_down": "Kursziel gesenkt", "beat": "Erwartungen übertroffen",
    "miss": "Erwartungen verfehlt", "guide_up": "Prognose erhöht", "guide_down": "Prognose gesenkt",
    "legal": "Klage/Ermittlung", "deal": "Übernahme/Fusion", "payout": "Dividende/Rückkauf",
}


def target_move(titles) -> np.ndarray:
    """Relative change of a price target if the headline states both figures, else NaN."""
    import pyarrow as pa
    import pyarrow.compute as pc
    text = pc.utf8_lower(pa.array([str(t or "") for t in titles], type=pa.string()))
    out = np.full(len(text), np.nan)
    about = pc.match_substring_regex(text, pattern=_ABOUT_TARGET).to_numpy(zero_copy_only=False)
    rows = np.flatnonzero(about)
    if not len(rows):
        return out
    part = text.take(pa.array(rows))
    for pattern in _MOVES:
        hit = pc.extract_regex(part, pattern=pattern)
        new, old = (pd.to_numeric(pd.Series(pc.struct_field(hit, k).to_pylist(), dtype=object).str.replace(",", ""),
                                  errors="coerce").to_numpy(float) for k in ("new", "old"))
        with np.errstate(divide="ignore", invalid="ignore"):
            move = np.where(old > 0, new / old - 1, np.nan)
        out[rows] = np.where(np.isfinite(out[rows]), out[rows], move)
    return out


def rule_bits(titles: pd.Series, symbols: pd.Series | None = None) -> np.ndarray:
    """Bit k is set if rule k matches. Each distinct title is examined once.
    With the companies the titles are about, the retailer Target is not taken for a price target."""
    import pyarrow as pa
    import pyarrow.compute as pc
    codes, uniq = pd.factorize(titles, use_na_sentinel=False)
    text = pc.utf8_lower(pa.array(pd.Series(uniq).fillna("").astype(str).tolist(), type=pa.string()))
    parts = [text.slice(i, 60_000) for i in range(0, len(text), 60_000)]

    def scan(job):
        k, i = job
        hit = pc.match_substring_regex(parts[i], pattern=list(PATTERNS.values())[k])
        return k, i, hit.to_numpy(zero_copy_only=False)

    bits = [np.zeros(len(p), np.int32) for p in parts]
    with ThreadPoolExecutor(12) as pool:
        for k, i, hit in pool.map(scan, [(k, i) for k in range(len(PATTERNS)) for i in range(len(parts))]):
            bits[i] |= hit.astype(np.int32) << k
    all_bits = np.concatenate(bits) if bits else np.zeros(0, np.int32)
    names = list(PATTERNS)
    up, down = 1 << names.index("target_up"), 1 << names.index("target_down")
    move = target_move(uniq)
    known = np.isfinite(move)                        # the figures decide, whatever the verb says
    all_bits[known] = (all_bits[known] & ~(up | down)) | np.where(
        move[known] > 0, up, np.where(move[known] < 0, down, 0)).astype(np.int32)
    out = all_bits[codes]
    if symbols is not None:
        shop = np.flatnonzero(np.asarray(symbols) == "TGT")
        vague = ~pd.Series(titles).iloc[shop].astype(str).str.contains(_CLEAR_TARGET, case=False).to_numpy(bool)
        out[shop[vague]] &= ~(up | down)
    return out


def unpack(bits: np.ndarray) -> np.ndarray:
    """[n] bit masks -> [n, rules] float matrix."""
    b = np.asarray(bits, np.int32)
    return ((b[:, None] >> np.arange(len(PATTERNS))) & 1).astype(np.float32)


def labels(bits: int) -> list[str]:
    return [LABELS_DE[n] for k, n in enumerate(PATTERNS) if (int(bits) >> k) & 1]
