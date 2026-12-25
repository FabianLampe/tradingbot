"""Der eigene Analyst liest, was Firmen seit dem letzten Lauf veröffentlicht haben, und schreibt seine Prognosen auf.

    python scripts/read_new_releases.py          läuft in jedem Morgen- und Abendlauf von allein mit

Das macht er nur, wenn er die Prüfung bestanden hat. Die Regeln stehen in src/runtime/record.py.
"""
from __future__ import annotations

import os
import sys
import traceback
import warnings
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"        # the graphics card belongs to the language model here
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import machine  # noqa: E402
from src.runtime import jobs, record  # noqa: E402

if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    machine.stay_in_background()
    if not record.on():
        print("Der Analyst hat die Prüfung nicht bestanden, oder sie steht noch aus. Es gibt nichts zu tun.")
        sys.exit(0)
    try:
        record.step(jobs.log)
    except Exception as e:  # noqa: BLE001  the run of the bot goes on without it
        jobs.log(f"  ! Eigener Analyst: {type(e).__name__}: {e}")
        with jobs.LOG.open("a", encoding="utf-8") as f:
            traceback.print_exc(file=f)
        sys.exit(1)
