"""Let the language model on this computer read the press releases of the learning years. Can be stopped at any time.

    python scripts/read_press_releases.py [--versteckte-jahre]

The hidden years 2022 to 2026 are only read once the questionnaire is final.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from src import machine  # noqa: E402
from src.runtime import jobs, reading, training  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--versteckte-jahre", action="store_true")
    a = ap.parse_args()
    machine.stay_in_background()
    try:
        with jobs.alone(config.JOURNAL_DIR / "reading.lock", "Das Lesen läuft schon."):
            training.clear()                   # an old request to stop does not count
            reading.run(reading.HIDDEN if a.versteckte_jahre else reading.LEARN, log=lambda s: print(s, flush=True))
    except jobs.Busy as e:
        print(e)
