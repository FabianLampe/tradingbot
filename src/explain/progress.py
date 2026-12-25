"""How far the bot is on its way to become its own analyst, and how long the rest will take.

Everything is counted from the files on disk, so it is right even after an interruption. The language model has to
store its answers in ANSWERS as <year>_<number>.parquet, one row per press release, then its progress shows by itself.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

import config
from src.data import press_releases

ANSWERS = config.NEWS_DIR / "press_answers"
LEARN, HIDDEN = range(2012, 2022), range(2022, 2027)
READ_LEARN, READ_HIDDEN = 60_697, 31_243       # releases of tradable shares; learning: 59,035 and 1,662 others read at first
READ_PER_HOUR = 3600 / 1.7                     # measured with a few texts on this computer
LOAD_PER_HOUR = 6.8 * 3600


@dataclass
class Step:
    name: str
    done: int
    total: int
    per_hour: float
    last: datetime | None                      # when the last part was stored
    running: bool = False
    note: str = ""                             # what it is doing right now, if that is not obvious

    @property
    def part(self) -> float:
        return min(1.0, self.done / self.total) if self.total else 0.0

    @property
    def hours_left(self) -> float:
        return max(0, self.total - self.done) / self.per_hour


def stored(folder: Path) -> pd.DataFrame:
    """One row per file: year, number of texts, when it was written. Only the file headers are read."""
    rows = []
    for p in folder.glob("[0-9]*_*.parquet"):
        try:
            rows.append((int(p.stem.split("_")[0]), pq.read_metadata(p).num_rows, p.stat().st_mtime))
        except (OSError, ValueError):          # being written or replaced right now
            continue
    return pd.DataFrame(rows, columns=["year", "n", "at"]).sort_values("at", ignore_index=True)


def speed(files: pd.DataFrame, otherwise: float) -> float:
    """Texts per hour over the last files without a longer break; `otherwise` if there are too few."""
    d = files.tail(8)
    gap = d["at"].diff()
    ok = (gap > 0) & (gap < 1800)
    return float(d.loc[ok, "n"].sum() / gap[ok].sum() * 3600) if ok.sum() >= 2 else otherwise


def running(lock: str) -> bool:
    """Is the loader or the reader running? Each holds its lock as long as it does."""
    from src.runtime import jobs
    try:
        with jobs.alone(config.JOURNAL_DIR / lock):
            return False
    except jobs.Busy:
        return True


def expected() -> dict[int, int]:
    """Press releases to load per year; those of 2026 came with the list."""
    n = press_releases.wanted().groupby("year").size()
    return {int(y): int(k) for y, k in n.items() if y in press_releases.YEARS}


def doing() -> str:
    """What the reader says about itself, if it is not simply reading."""
    try:
        text = (config.JOURNAL_DIR / "reading.txt").read_text(encoding="utf-8").split("\n", 1)[1]
    except (OSError, IndexError):
        return ""
    return "" if text == "liest" else text


def _step(name: str, files: pd.DataFrame, total: int, per_hour: float) -> Step:
    last = datetime.fromtimestamp(files["at"].max()) if len(files) else None
    return Step(name, int(files["n"].sum()), total, per_hour, last)


def steps(todo: dict[int, int]) -> tuple[Step, pd.DataFrame, list[Step]]:
    """(download, its years, reading of the learning years and of the hidden years)"""
    texts, answers = stored(press_releases.DIR), stored(ANSWERS)
    load = _step("Texte laden", texts, sum(todo.values()), speed(texts, LOAD_PER_HOUR))
    load.running = running("press.lock")
    years = pd.DataFrame({"year": list(todo), "total": list(todo.values())})
    years["done"] = years["year"].map(texts.groupby("year")["n"].sum()).fillna(0).astype(int)
    pace = speed(answers, READ_PER_HOUR)
    read = [_step(name, answers[answers["year"].isin(span)], total, pace)
            for name, span, total in (("Lernjahre lesen", LEARN, READ_LEARN), ("Versteckte Jahre lesen", HIDDEN, READ_HIDDEN))]
    if running("reading.lock"):                # the hidden years come after the learning years
        now = read[0] if read[0].done < read[0].total else read[1]
        now.running, now.note = True, doing()
    return load, years, read


def duration(hours: float) -> str:
    if hours < 1:
        n = max(1, round(hours * 60))
        return "1 Minute" if n == 1 else f"{n} Minuten"
    if hours < 48:
        n = round(hours)
        return "1 Stunde" if n == 1 else f"{n} Stunden"
    return f"{hours / 24:.1f} Tage".replace(".", ",")
