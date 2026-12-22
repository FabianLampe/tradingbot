"""Data-quality pass for stocks that left the S&P 500.

Yahoo reuses tickers: after a delisting the same symbol can point to a
different security (e.g. SBNY, PARA). For every ticker that is no longer an
index member this script
  - deletes the file if its data starts after the removal date,
  - cuts the history 5 days after the removal date,
  - deletes the file if it still has >= 2 daily moves above 50 %.
Removed files are listed in data/meta/bad_tickers.txt.

    python scripts/clean_prices.py
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

import config
from src.data import universe
from src.storage import db


def main():
    se = pd.read_csv(config.META_DIR / "sp500_hist" / "start_end.csv",
                     parse_dates=["start_date", "end_date"])
    se["ticker"] = se["ticker"].str.replace(".", "-", regex=False)
    current = set(universe.symbols())
    last_end = se.groupby("ticker")["end_date"].max()      # NaT -> still member
    still = set(se.loc[se["end_date"].isna(), "ticker"]) | current | set(universe.etf_symbols())
    bad, cut = [], []
    for t, end in last_end.items():
        if t in still or pd.isna(end) or not db.price_path(t).exists():
            continue
        df = db.read_prices(t)
        if df.index.min() > end:
            bad.append((t, "Daten beginnen nach Index-Austritt"))
            db.price_path(t).unlink()
            continue
        df = df[df.index <= end + pd.Timedelta(days=5)]
        r = df["adj_close"].pct_change().abs()
        if (r > 0.5).sum() >= 2:
            bad.append((t, f"{int((r > 0.5).sum())} Tagessprünge > 50 %"))
            db.price_path(t).unlink()
            continue
        db.write_prices(t, df)
        cut.append(t)
    lines = [f"{t}\t{why}" for t, why in bad]
    (config.META_DIR / "bad_tickers.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"gekürzt: {len(cut)}, entfernt: {len(bad)}")
    for line in lines:
        print("  ", line)


if __name__ == "__main__":
    main()
