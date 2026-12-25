"""Train the analyst: let the language model on this computer read the press releases of the learning years, check it on
fresh ones, read the hidden years 2022 to 2026 and run the one test on them. Can be stopped at any time and goes on where
it was. The rules of the test stand in src/model/press_exam.py.

    python scripts/read_press_releases.py
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from src import machine  # noqa: E402
from src.runtime import jobs, reading, training  # noqa: E402

if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    machine.stay_in_background()
    try:
        with jobs.alone(config.JOURNAL_DIR / "reading.lock", "Das Lesen läuft schon."):
            training.clear()                   # an old request to stop does not count
            reading.train(log=lambda s: print(s, flush=True))
    except jobs.Busy as e:
        print(e)
