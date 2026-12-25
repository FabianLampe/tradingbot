"""Print how far the training is, as one line of JSON, for the display in the Claude Code chat. Only reads."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from src.explain import progress  # noqa: E402

DAYS = ["Mo", "Di", "Mi", "Do", "Fr", "Sa", "So"]


def number(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def row(label: str, s: progress.Step, now: datetime) -> dict:
    if s.done >= s.total:
        state = "fertig"
    elif s.running and s.note:
        state = s.note
    elif s.running:
        end = now + timedelta(hours=s.hours_left)
        state = f"noch etwa {progress.duration(s.hours_left)} (bis {DAYS[end.weekday()]} {end:%H:%M})"
    else:
        state = "angehalten"
    return {"label": label, "part": s.part, "text": f"{s.part * 100:.1f} %".replace(".", ",") + f" · {number(s.done)} von {number(s.total)} · {state}"}


def status(now: datetime | None = None) -> dict:
    now = now or datetime.now()
    load, _, (learn, hidden) = progress.steps(progress.expected())
    rows = [row("Lesen", learn, now), row("Download", load, now)]
    if hidden.done or hidden.running:
        rows.insert(1, row("Versteckte Jahre", hidden, now))
    try:
        d = json.loads((config.DATA_DIR / "results" / "analyst" / "status.json").read_text(encoding="utf-8"))
        n, enough = d["horizons"][str(d["horizon"])]["forecasts"], d["rule"]["enough"]
        early = "vorläufig " if learn.done < learn.total and d["verdict"] != "zu früh" else ""
        rows.append({"label": "Lernen", "part": min(1.0, n / enough), "text": f"{number(n)} von {number(enough)} Prognosen · Urteil: {early}{d['verdict']}"})
        d = json.loads((config.DATA_DIR / "results" / "analyst" / "hidden.json").read_text(encoding="utf-8"))
        rows.append({"label": "Prüfung", "part": 1.0, "text": f"2022 bis 2026: {d['verdict']}"})
    except (OSError, ValueError, KeyError):
        pass
    return {"rows": rows, "at": f"{now:%H:%M}"}


if __name__ == "__main__":
    print(json.dumps(status()))
