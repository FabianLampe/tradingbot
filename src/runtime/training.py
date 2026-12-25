"""Start and stop the reading of the press releases, for the button on the dashboard.

Stopping is a request: a small file the reader looks for after every text. It then stores what it has and ends by
itself, so nothing that was read is lost. The reader does not depend on the dashboard: closing that does not stop it.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time

import config
from src.explain import progress

STOP = config.JOURNAL_DIR / "reading.stop"
OUTPUT = config.JOURNAL_DIR / "reading.log"
SCRIPT = config.PROJECT_ROOT / "scripts" / "read_press_releases.py"
LOCK = "reading.lock"


def stopping() -> bool:
    return STOP.exists()


def clear() -> None:
    STOP.unlink(missing_ok=True)


def rest(seconds: float) -> None:
    """Sleep, but wake up when the reader is asked to stop."""
    end = time.monotonic() + seconds
    while not stopping() and (left := end - time.monotonic()) > 0:
        time.sleep(min(1.0, left))


def _wait(done, seconds: float) -> bool:
    end = time.monotonic() + seconds
    while not done():
        if time.monotonic() > end:
            return False
        time.sleep(0.5)
    return True


def start(wait: float = 60) -> str | None:
    """Start the reader without a window. None if it runs, otherwise what went wrong."""
    if progress.running(LOCK):
        return None
    clear()
    hidden = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {"start_new_session": True}
    with OUTPUT.open("w", encoding="utf-8") as f:
        p = subprocess.Popen([sys.executable, "-X", "utf8", str(SCRIPT)], cwd=config.PROJECT_ROOT, stdin=subprocess.DEVNULL,
                             stdout=f, stderr=subprocess.STDOUT, **hidden)
    _wait(lambda: progress.running(LOCK) or p.poll() is not None, wait)
    if progress.running(LOCK):
        return None
    lines = OUTPUT.read_text(encoding="utf-8", errors="replace").strip().splitlines()
    return lines[-1] if lines else "Es kam keine Rückmeldung."


def stop(wait: float = 20) -> bool:
    """Ask the reader to stop. True if it has ended, False if it still needs a moment."""
    if not progress.running(LOCK):
        return True
    STOP.touch()
    return _wait(lambda: not progress.running(LOCK), wait)
