"""Learn from the answers read so far (learning years only) and store the result for the dashboard page "Training".

    python scripts/learn_press_releases.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import machine  # noqa: E402
from src.model import press_model  # noqa: E402

if __name__ == "__main__":
    machine.stay_in_background()
    press_model.update()
