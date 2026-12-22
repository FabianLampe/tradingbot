"""Morgenlauf: Nachrichten der Nacht laden, 1.500 Firmen bewerten, Orders für die Eröffnung aufschreiben.

    python scripts/run_premarket.py          am besten um 14:30 Uhr deutscher Zeit
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.runtime import jobs  # noqa: E402

if __name__ == "__main__":
    jobs.main(jobs.morning, __doc__)
