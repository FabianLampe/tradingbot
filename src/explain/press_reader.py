"""The language model on this computer reads press releases and fills in a questionnaire.

It only reports what a text says. It neither predicts prices nor knows, as far as that can be avoided, which company
and which year it is reading: names, tickers, people to contact and years are replaced before. Otherwise it could
"remember" from its training how things turned out. Which answers matter is learned elsewhere, from prices.

The questionnaire is fixed by VERSION. Answers of different versions must never be mixed.
"""
from __future__ import annotations

import json
import re

import requests

from src.explain.analyst import HOST, MODEL

URL = HOST.replace("localhost", "127.0.0.1") + "/api/chat"      # Windows needs two seconds to look up "localhost"

VERSION = 5
HEAD, MORE = 8500, 3000                # characters: the beginning, and what is said about the future further behind

CHOICES = {
    "guidance": ["raised", "lowered", "confirmed", "first_given", "mixed", "none"],
}
FACTS = ["results", "unusual_gain", "unusual_cost"]
MARKS = ["sales", "profit", "margins", "demand", "outlook", "cash_flow", "debt", "costs", "breadth", "payout"]
SCHEMA = {"type": "object",
          "properties": {**{k: {"type": "string", "enum": v} for k, v in CHOICES.items()},
                         **{k: {"type": "integer", "minimum": -2, "maximum": 2} for k in MARKS},
                         **{k: {"type": "boolean"} for k in FACTS}},
          "required": [*FACTS, *CHOICES, *MARKS]}

SYSTEM = """You read a company's press release and fill in a questionnaire. Report only what the text supports. Do not guess who the company is and do not predict its share price. Company and years are masked: Y0 is the year of publication, Y-1 the year before, Y+1 the next.
results: true if the text reports or previews sales or profit, false for anything else.
guidance: what happens to the company's OWN numeric forecast. raised / lowered = compared with its earlier forecast; confirmed = unchanged; first_given = a forecast with no word on an earlier one; mixed = parts up, parts down; none = no forecast.
unusual_gain: true only if the text names a specific one-time gain that lifted the latest quarter's profit (sale of a business or property, tax benefit, settlement won).
unusual_cost: true only if the text names a specific one-time cost that reduced the latest quarter's profit (restructuring, impairment, merger costs, legal charge).
Marks from -2 to 2. Judge the LATEST QUARTER, not the full year, and compare it with the same quarter a year earlier. Use the full range: 0 only if unchanged or not mentioned, 1 or -1 = somewhat, 2 or -2 = strongly.
sales: -2 fall over 10%, -1 fall, 1 rise, 2 rise over 10%.
profit: underlying profit without one-offs. -2 loss widens or fall over 20%, -1 fall, 1 rise, 2 rise over 20% or turn to profit.
margins: margin shrinks (-) or grows (+).
demand: orders, volumes, customers, traffic, backlog, loans.
outlook: how management describes the coming months. Ignore legal boilerplate.
cash_flow: weaker (-) or stronger (+).
debt: debt, liquidity or loan losses worsen (-) or improve (+).
costs: cost pressure (-) or savings that work (+).
breadth: weakness in most parts of the business (-) or strength in most parts (+); 0 if mixed.
payout: dividend or buyback cut (-) or raised, new or extended (+)."""

_EXCHANGE = r"(?i:\(\s*(?:the\s+[\"“”']?company[\"“”']?|(?:NYSE|NASDAQ|AMEX|OTC)[^)]{0,40})\s*\))"
_BEFORE_TICKER = re.compile(r"((?:[A-Z][\w&.'’\-]*,?\s+(?:(?:of|and|the|&)\s+)?){1,7})" + _EXCHANGE)
_LEGAL = re.compile(r"\b(?:inc|incorporated|corp|corporation|co|company|companies|ltd|limited|llc|plc|lp|l\.p|n\.?v|s\.?a|holdings?|group|the)\b\.?", re.I)
_CONTACT = re.compile(r"@|https?:|www\.|\b\d{3}[).\-\s]{1,2}\s?\d{3}[.\-]\d{4}\b|^\W*(?:media|investors?|analysts?|press|news)?\s*(?:relations)?\s*contacts?\b|^for (?:immediate )?release|^exhibit|\.htm", re.I)
_LEGALESE = re.compile(r"forward-looking statements?|safe harbor|private securities litigation|undertakes? no obligation|non-GAAP (?:financial )?measures?", re.I)
_FUTURE = re.compile(r"\b(?:outlook|guidance|expects?|anticipates?|forecasts?|full[- ]year|raises?|lowers?)\b", re.I)
_TABLES = re.compile(r"^.{0,80}(?:balance sheets?|statements? of (?:consolidated )?(?:operations|income|earnings|cash)).{0,60}$", re.I | re.M)
# words that are company names and everyday words of these texts at the same time
_COMMON = {"first", "general", "american", "united", "national", "international", "energy", "financial", "bank", "global", "capital", "health",
           "home", "southern", "northern", "western", "eastern", "public", "service", "services", "systems", "technologies", "technology", "digital",
           "world", "advanced", "applied", "standard", "new", "north", "south", "west", "east", "power", "gas", "oil", "water", "medical", "insurance",
           "trust", "properties", "realty", "resources", "industries", "products", "brands", "best", "target", "gap", "key", "business", "natural",
           "consolidated", "total", "net", "quarter", "data", "american", "community", "federal", "industrial", "life", "air", "auto", "retail", "steel",
           "management", "partners", "solutions", "software", "networks", "communications", "media", "foods", "food", "stores", "materials", "growth",
           "progressive", "central", "pacific", "atlantic", "universal", "premier", "select", "core", "summit", "liberty", "building", "gold", "silver"}


_TITLE = r"(?i:(?:the\s+)?(?:\w+(?:'s|’s)\s+)?(?:executive |senior |vice |co-?|interim |founder|group |corporate )*(?:chair\w*|president|chief|ceo|cfo|director|treasurer))"
_CAP = r"[A-Z][\w.'’\-]*"
_BOSS = re.compile(rf"\b{_CAP}(?: {_CAP}){{1,3}}(?=,? (?:Jr\.,? |III,? )?{_TITLE}\b)|(?<=\bsaid )(?:Dr\. |Mr\. |Ms\. )?{_CAP}(?: {_CAP}){{1,3}}|\b(?:Dr|Mr|Ms|Mrs)\. {_CAP}(?: {_CAP}){{0,2}}")
_PLACE = re.compile(r"^\W*[A-Z][A-Za-z .,'’]{2,40}(?=\W{0,6}(?:\(?(?:BUSINESS|PR ?N|GLOBE|MARKET)|\(?(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.? \d))", re.M)

_NO_PLACE = re.compile(r"\b(?:ended|ending|end|as|of|for|the|on|at|since|through|until|from|to|months?|quarters?|weeks?|years?|fiscal|dated?|and|period)\b", re.I)


def _name_patterns(text: str, names: list[str]) -> list[str]:
    found = [m.group(1) for m in _BEFORE_TICKER.finditer(text[:6000])]
    out: set[str] = set()
    for n in [*names, *found]:
        n = re.sub(r"\s+", " ", n).strip(" ,.")
        n = re.sub(r"^(?:.*\b(?:today|that|by|at|for|by|said)\s+)", "", n)
        core = re.sub(r"\s+", " ", _LEGAL.sub(" ", re.sub(r"[/\\].*$", "", n))).strip(" ,.&-")
        for x in (n, core):
            if len(x) >= 3 and x.lower() not in _COMMON:
                out.add(x)
        first = core.split(" ")[0].strip(",.") if core else ""
        if len(first) >= 4 and first.lower() not in _COMMON and first[0].isupper():
            out.add(first)
    return sorted(out, key=len, reverse=True)


def mask(text: str, names: list[str], tickers: list[str], year: int) -> str:
    """Hide who is speaking and when."""
    for n in _name_patterns(text, names):
        text = re.sub(rf"(?<!\w){re.escape(n)}(?!\w)", "COMPANY", text, flags=re.I)
    text = re.sub(r"\((?:NYSE|NASDAQ|AMEX|OTC)[^)]{0,60}\)", "", text, flags=re.I)
    for t in tickers:
        if len(t) >= 3:
            text = re.sub(rf"(?<!\w){re.escape(t)}(?!\w)", "COMPANY", text)

    text = _PLACE.sub(lambda m: m.group() if _NO_PLACE.search(m.group()) else "CITY ", text)
    last = {m.group().split()[-1].strip(".,'’") for m in _BOSS.finditer(text)}
    text = _BOSS.sub("MANAGER", text)
    for n in last:                             # later in the text only the family name is used
        if len(n) >= 4 and n.lower() not in _COMMON and n != "COMPANY" and not re.search(rf"(?<!\w){re.escape(n.lower())}(?!\w)", text):
            text = re.sub(rf"(?<!\w){re.escape(n)}(?!\w)", "MANAGER", text)

    def relative(m: re.Match) -> str:
        d = int(m.group()) - year
        return f"Y{d:+d}" if d else "Y0"
    return re.sub(r"(?<![\d$,.])(?:19[89]\d|20[0-4]\d)(?!\d|[,.]\d)", relative, text)


def shorten(text: str) -> str:
    """The part worth reading: the beginning without contacts, and what is said about the future before the tables."""
    lines = [x for x in text.splitlines() if x.strip() and not (len(x) < 200 and _CONTACT.search(x)) and not _LEGALESE.search(x)]
    text = "\n".join(lines)
    cut = _TABLES.search(text, 2500)
    head = text[:min(HEAD, cut.start() if cut else HEAD)]
    rest, size = [], 0
    for x in text[len(head):].splitlines():
        if 60 < len(x) and x.count("|") < 3 and _FUTURE.search(x) and size + len(x) < MORE:
            rest.append(x)
            size += len(x)
    return head + ("\n[...]\n" + "\n".join(rest) if rest else "")


def prepare(text: str, names: list[str], tickers: list[str], year: int) -> str:
    return shorten(mask(text, names, tickers, year))


def read(prepared: str, timeout: int = 180) -> dict | None:
    """The filled-in questionnaire, or None if there is no usable answer."""
    try:
        r = requests.post(URL, timeout=timeout, json={
            "model": MODEL, "stream": False, "format": SCHEMA, "think": False, "keep_alive": "3m",
            "options": {"temperature": 0, "seed": 1, "num_ctx": 5120, "num_predict": 200},
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prepared}]})
        r.raise_for_status()
        d = json.loads(r.json()["message"]["content"])
        if any(d[k] not in v for k, v in CHOICES.items()):
            return None
        return {**{k: bool(d[k]) for k in FACTS}, **{k: d[k] for k in CHOICES}, **{k: max(-2, min(2, int(d[k]))) for k in MARKS}}
    except (requests.RequestException, ValueError, KeyError, TypeError):
        return None
