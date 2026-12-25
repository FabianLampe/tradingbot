"""The dashboard runs for weeks, and Streamlit only loads again what lies in app/. This does it for the rest of the code, so
that changes count without a restart, as they do for the runs of the bot."""
from __future__ import annotations

import sys
from pathlib import Path


def renew(root: Path, known: dict, names: tuple[str, ...] = ("config", "src")) -> bool:
    """Forget the loaded code if a file of it has changed, so that the imports load it again. `known` holds what was there
    the last time and has to outlive the call. True if something was forgotten."""
    files = [p for n in names for p in (root / f"{n}.py", *(root / n).rglob("*.py")) if p.exists()]
    now = {str(p): p.stat().st_mtime_ns for p in files}
    if known.get("files") == now:
        return False
    old = [n for n in list(sys.modules) if n.split(".")[0] in names]
    for n in old:
        sys.modules.pop(n, None)
    known["files"] = now
    return bool(old)
