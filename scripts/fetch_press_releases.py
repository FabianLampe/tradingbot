"""Load the press releases with the quarterly results since 2004. Can be stopped and started again at any time.

    python scripts/fetch_press_releases.py [--jahre 2015 2016] [--hoechstens 200]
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
from src.data import press_releases  # noqa: E402
from src.runtime import jobs  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jahre", type=int, nargs="*")
    ap.add_argument("--hoechstens", type=int)
    a = ap.parse_args()
    machine.stay_in_background()
    try:
        with jobs.alone(config.JOURNAL_DIR / "press.lock", "Die Pressemitteilungen werden schon geladen."):
            press_releases.update(a.jahre, a.hoechstens, log=lambda s: print(s, flush=True))
    except jobs.Busy as e:
        print(e)
