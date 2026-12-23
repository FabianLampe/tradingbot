"""Rechnet alle Strategien über alle Jahre nach und speichert das Ergebnis.

    python scripts/run_backtest.py                       bis zum letzten Börsentag
    python scripts/run_backtest.py --until 2025-12-18    nur der Entwicklungszeitraum
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import machine  # noqa: E402
from src.features import model_input  # noqa: E402
from src.model import ranking  # noqa: E402
from src.model.table import make_table  # noqa: E402
from src.portfolio import backtest  # noqa: E402


def table(results: dict[str, dict]) -> str:
    out = []
    for name, s in results.items():
        for label, rows in s["variants"].items():
            out += [f"\n{name}, {label}", f"{'':32s}{'pro Jahr':>9s}{'Schwankung':>12s}{'Rendite/Risiko':>16s}{'größter Verlust':>17s}"]
            for n, r in rows.items():
                out.append(f"{n:32s}{r['cagr']:9.1%}{r['vol']:12.1%}{r['sharpe']:16.2f}{r['maxdd']:17.1%}")
            z = s["luck"][label]
            out.append(f"Zufall: bei kaum merklich anderen Punktzahlen {z['low']:.1%} bis {z['high']:.1%}, im Mittel {z['mean']:.1%}")
    shown = []
    for name, s in results.items():                           # most strategies follow the same ranking
        if s["signals"] in shown:
            continue
        shown.append(s["signals"])
        out.append(f"\nTrefferquote der Rangliste, der {name} folgt (Korrelation mit der späteren Rendite, in %; t = Sicherheit)")
        for label, q in s["signals"].items():
            out.append(f"{label}: " + ", ".join(f"{g} {v['ic'] * 100:+.2f} (t {v['t']:.1f})" for g, v in q.items()))
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--until", default=None, help="letzter Tag (JJJJ-MM-TT)")
    ap.add_argument("--out", default=None, help="Ordner für die Ergebnisse")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    machine.stay_in_background()
    t = time.time()
    x = model_input.build(until=a.until, verbose=True, read=backtest.READ)
    tab = make_table(x)
    full = ranking.rank_companies(tab, x.y, x.ok, x.m.days)
    plain = ranking.rank_companies(tab, x.y, x.ok, x.m.days, without=backtest.NEWS_SIGNALS)
    print(f"  Daten und Ranglisten fertig nach {time.time() - t:.0f} s", flush=True)
    print(table(backtest.run(x, full, plain, Path(a.out) if a.out else backtest.OUT)))
    print(f"\nGespeichert in {a.out or backtest.OUT}  ({time.time() - t:.0f} s)")


if __name__ == "__main__":
    main()
