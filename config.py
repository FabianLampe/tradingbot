"""Project-wide configuration.

Loads .env once and exposes constants used by every module.
Importing this module has no side effects beyond reading the .env file.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")

# ---- Storage paths ----
# A relative DATA_DIR is meant relative to the project, not to wherever the
# program happens to be started from (scheduler, dashboard, shell ...).
_data = Path(os.getenv("DATA_DIR") or "data")
DATA_DIR = (_data if _data.is_absolute() else PROJECT_ROOT / _data).resolve()
PRICES_DIR = DATA_DIR / "prices"
NEWS_DIR = DATA_DIR / "news"
MACRO_DIR = DATA_DIR / "macro"
META_DIR = DATA_DIR / "meta"
MODELS_DIR = DATA_DIR / "models"
JOURNAL_DIR = DATA_DIR / "journal"
CONFIG_DIR = PROJECT_ROOT / "config"

for d in (PRICES_DIR, NEWS_DIR, MACRO_DIR, META_DIR, MODELS_DIR, JOURNAL_DIR):
    d.mkdir(parents=True, exist_ok=True)


# ---- API keys (None if not set — modules check before calling) ----
FRED_API_KEY = os.getenv("FRED_API_KEY") or None

# ---- Defaults ----
# History depth for initial S&P 500 download. 15y is enough to span
# 2008 crisis, 2020 COVID crash, and 2022 rate-hike cycle.
DEFAULT_HISTORY_YEARS = 15
DEFAULT_BENCHMARK = "^GSPC"  # S&P 500 index itself
