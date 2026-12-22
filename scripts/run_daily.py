"""Abendlauf: Orders des Tages zu echten Kursen abrechnen, Konto bewerten, vorläufigen Plan machen.

    python scripts/run_daily.py              ab 22:45 Uhr deutscher Zeit
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.runtime import jobs  # noqa: E402

if __name__ == "__main__":
    jobs.main(jobs.evening, __doc__)
