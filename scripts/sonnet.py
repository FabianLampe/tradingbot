"""Sonnet handelt zum Vergleich mit: zeigt dem Sprachmodell die Lage und schreibt seine Orders auf.

    python scripts/sonnet.py lage                    was Sonnet vor der Entscheidung sieht
    python scripts/sonnet.py info NVDA MSFT          mehr zu einzelnen Firmen
    python scripts/sonnet.py handeln auftrag.json    Entscheidung für die nächste Eröffnung

auftrag.json, in Prozent des Kontos (minus = Leerverkauf, nicht genannte Aktien werden verkauft):
    {"begruendung": "...", "ziel": {"MPC": 30, "NVDA": -10, "ETF3": 20}, "gruende": {"MPC": "..."}}
"""
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.german import euro  # noqa: E402
from src.portfolio import strategies  # noqa: E402
from src.runtime import guest, jobs, paper  # noqa: E402


def act(file: str) -> str:
    a = json.loads(Path(file).read_text(encoding="utf-8"))
    with jobs.alone():                                   # never while the evening run is booking
        plan = guest.decide({s: float(v) / 100 for s, v in a["ziel"].items()}, a["begruendung"], a.get("gruende"))
    jobs.log(f"Sonnet: {plan['orders']} Orders für die Eröffnung am {date.fromisoformat(plan['trade_day']):%d.%m.%Y}")
    return "\n".join(f"{o.action}: {guest.NAME.get(o.symbol, o.symbol)} {euro(abs(o.value))}"
                     for o in paper.open_orders(strategies.SONNET.account).itertuples()) or "Keine Orders nötig."


def main(a: list[str]) -> None:
    if a[:1] == ["lage"]:
        print(guest.picture())
    elif a[:1] == ["info"] and a[1:]:
        print(guest.details([s.upper() for s in a[1:]]))
    elif a[:1] == ["handeln"] and len(a) == 2:
        try:
            print(act(a[1]))
        except (ValueError, KeyError, RuntimeError) as e:
            sys.exit(f"NICHT ANGENOMMEN: {e}")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
