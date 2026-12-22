"""Wochenlauf: neue Börsenkürzel und neue Firmen aufnehmen, auch die selten gehandelten Aktien auffrischen.

    python scripts/run_weekly.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.runtime import jobs  # noqa: E402

if __name__ == "__main__":
    sys.exit(0 if jobs.weekly() else 1)
