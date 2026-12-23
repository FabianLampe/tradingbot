"""Baut die ganze Datenbasis neu auf. Nur nötig, wenn der Ordner data/ fehlt oder kaputt ist.

    python scripts/build_history.py                 lädt fehlende Archive (rund 6 GB) und baut alles
    python scripts/build_history.py --nur-bauen     lädt nichts, baut neu aus data/raw

Schneller geht es, den Ordner data/ (ohne data/raw) von einem anderen Rechner zu kopieren.

Quellen, alle offen und ohne Anmeldung:
  Kurse         Yahoo Finance, defeatbeta/yahoo-finance-data, FNSPID (auch verschwundene Firmen)
  Schlagzeilen  FNSPID 2009-2023, Yahoo Finance ab 2025, AlphaDojo ab 2025
  Behörde SEC   8-K-Meldungen (ZipLime/sec-8k-events), Bilanzen (companyfacts), Insiderhandel (Form 4)
  Leerverkäufe  Börsenaufsicht FINRA, zwei Berichte im Monat seit Ende 2017
  Bitcoin       Börse Bitstamp 2014-2024, danach der Fonds IBIT von Yahoo Finance
"""
from __future__ import annotations

import argparse
import io
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import requests  # noqa: E402

import config  # noqa: E402
from src import machine  # noqa: E402
from src.data import (bitcoin, fundamentals, insiders, listings, names, news_archive, prices, refresh,  # noqa: E402
                      sec_events, universe, us_universe)
from src.features.text_encoder import encode_missing  # noqa: E402
from src.runtime import jobs  # noqa: E402
from src.storage import db  # noqa: E402

RAW = config.DATA_DIR / "raw"
MEMBERS = config.CONFIG_DIR / "sp500_history.csv.gz"          # github.com/fja05680/sp500 (MIT), state of August 2026
FACTS = "https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip"
BETA = [f"data/US/{n}.parquet" for n in ("stock_prices", "stock_profile", "stock_dividend_events", "stock_split_events",
                                         "stock_shares_outstanding", "stock_tailing_eps", "stock_revenue_breakdown",
                                         "stock_earning_calendar")]
CLOCK = time.time()


def say(text: str) -> None:
    print(f"[{(time.time() - CLOCK) / 60:5.1f} min] {text}", flush=True)


# ------------------------------------------------------------- downloads ----

def save(url: str, target: Path) -> None:
    """Download a file; an interrupted download never looks like a finished one."""
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(target.suffix + ".part")
    with requests.get(url, headers=sec_events.USER_AGENT, stream=True, timeout=60) as r:
        r.raise_for_status()
        with part.open("wb") as f:
            for block in r.iter_content(1 << 20):
                f.write(block)
    part.replace(target)


def from_hub(repo: str, files: list[str], folder: Path) -> None:
    from huggingface_hub import hf_hub_download
    for f in files:
        if not (folder / f).exists():
            say(f"lade {repo}: {f}")
            hf_hub_download(repo, f, repo_type="dataset", local_dir=str(folder))


class RemoteFile(io.RawIOBase):
    """Random access to one file on huggingface.co.

    The site allows 3,000 look-ups in five minutes and every plain read is one. The
    storage server behind it does not count, so its address is looked up only once.
    """

    def __init__(self, repo: str, name: str):
        self.url = f"https://huggingface.co/datasets/{repo}/resolve/main/{name}"
        self.net, self.place, self.address = requests.Session(), 0, None
        self.size = int(self._ask(0, 0).headers["Content-Range"].rpartition("/")[2])

    def _ask(self, first: int, last: int) -> requests.Response:
        for attempt in range(8):
            try:
                r = self.net.get(self.address or self.url, timeout=60,
                                 headers={**sec_events.USER_AGENT, "Range": f"bytes={first}-{last}"})
                if r.status_code == 206:
                    self.address = r.url
                    return r
                if r.status_code == 429:
                    time.sleep(60)
                self.address = None                    # expired: look it up again
            except requests.RequestException:
                time.sleep(2 ** attempt)
        raise OSError(f"{self.url}: keine Antwort")

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = 0) -> int:
        self.place = offset + (0, self.place, self.size)[whence]
        return self.place

    def tell(self) -> int:
        return self.place

    def read(self, n: int = -1) -> bytes:
        last = self.size if n is None or n < 0 else min(self.place + n, self.size)
        if last <= self.place:
            return b""
        block = self._ask(self.place, last - 1).content
        self.place += len(block)
        return block


def columns_only(repo: str, target: Path, columns: list[str], prefix: str = "data/", symbol: str | None = None,
                 wanted: set[str] = frozenset()) -> None:
    """Read a few columns of a huge remote table (the article texts stay where they are)."""
    if target.exists():
        return
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi
    files = [f for f in HfApi().list_repo_files(repo, repo_type="dataset") if f.startswith(prefix) and f.endswith(".parquet")]
    say(f"lese Schlagzeilen aus {repo} ({len(files)} Dateien)")
    keep = pa.array(sorted(wanted))

    def one(job: tuple[str, int, int]):
        name, a, b = job
        with pq.ParquetFile(RemoteFile(repo, name), pre_buffer=True) as f:
            t = f.read_row_groups(list(range(a, b)), columns=columns).replace_schema_metadata(None)
        return t.filter(pc.is_in(t[symbol], keep)) if symbol else t

    with ThreadPoolExecutor(16) as pool:
        groups = list(pool.map(lambda f: pq.ParquetFile(RemoteFile(repo, f)).num_row_groups, files))
        jobs = [(f, a, min(a + 20, n)) for f, n in zip(files, groups) for a in range(0, n, 20)]
        t = pa.concat_tables(list(pool.map(one, jobs)), promote_options="permissive")
    target.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(t, target.with_suffix(".part"), compression="zstd")
    target.with_suffix(".part").replace(target)


def download() -> None:
    from huggingface_hub import snapshot_download
    from_hub("defeatbeta/yahoo-finance-data", BETA, RAW / "defeatbeta")
    from_hub("Zihan1004/FNSPID", ["Stock_price/full_history.zip"], RAW / "fnspid_prices")
    from_hub("AlphaDojo/dojo_stock_news", ["data.parquet"], RAW / "dojo")
    say("lade SEC-Meldungen")                          # many files: the library itself skips the finished ones
    snapshot_download("ZipLime/sec-8k-events", repo_type="dataset", local_dir=str(RAW / "sec8k"),
                      allow_patterns=["data/items/*", "data/filings/*", "data/entity_map/*", "README.md"])
    say("lade Bilanzen und Insidermeldungen")
    save(FACTS, fundamentals.ZIP)
    insiders.download()


def download_headlines() -> None:
    """After the companies are known: only their headlines are kept."""
    ids = {s.removesuffix(".OLD") for s in us_universe.registry().index} | set(universe.ticker_table())
    ids |= {*universe.RENAMED, *universe.REUSED, *universe.etf_symbols()}
    wanted = ids | {s.replace("-", ".") for s in ids}
    cols = ["Date", "Article_title", "Stock_symbol", "Publisher"]
    for repo, name in (("sabareesh88/FNSPID_external", "headlines_wide"), ("sabareesh88/FNSPID_nasdaq", "headlines_nasdaq_wide")):
        columns_only(repo, RAW / "fnspid" / f"{name}.parquet", cols, symbol="Stock_symbol", wanted=wanted)
    columns_only("defeatbeta/yahoo-finance-data", RAW / "defeatbeta" / "stock_news_headlines.parquet",
                 ["uuid", "symbol", "title", "publisher", "report_date", "type"], prefix="data/US/stock_news.parquet")


# ------------------------------------------------------------------ build ----

def build(online: bool) -> None:
    if not universe.PIT_FILE.exists():
        universe.PIT_FILE.parent.mkdir(parents=True, exist_ok=True)
        db.save(pd.read_csv(MEMBERS), universe.PIT_FILE)
    prices.import_splits()
    if online:
        say("Kurse der heutigen S&P-500-Aktien und ETFs von Yahoo")
        prices.refresh(universe.symbols() + universe.etf_symbols())
        names.update()
    elif not (config.PRICES_DIR / "SPY.parquet").exists():
        sys.exit("Der Kurs des S&P 500 fehlt. Bitte einmal ohne --nur-bauen starten.")
    say("Kurse und Register der umsatzstärksten US-Firmen")
    before = us_universe.registry() if us_universe.REGISTRY.exists() else None
    reg = us_universe.import_archives()
    symbols = reg["symbol"].tolist()
    if before is not None:
        listings.follow_account(before)
    if online:
        say("Kurse neuer Firmen mit Aktiensplits direkt von Yahoo")
        say(f"{len(us_universe.refetch_split(reg.attrs['written']))} Firmen ersetzt")

    say("SEC-Meldungen")
    old = sec_events.load() if sec_events.EVENTS.exists() else None
    new = sec_events.build(symbols)
    if old is not None:                                # reports the bot collected after the archive ended
        sec_events.append_live(old[(old["known_at"] > new["known_at"].max()) & old["symbol"].isin(symbols)])
    say("Bilanzen")
    fundamentals.build(pd.read_csv(sec_events.CIK_FILE, dtype=str, keep_default_na=False))
    say("Insidermeldungen")
    insiders.build()

    if online:
        download_headlines()
    say("Schlagzeilen zusammenführen")
    news = news_archive.build()
    say(f"{len(news):,} Schlagzeilen, Sprachmodelle lesen die neuen davon (beim ersten Mal dauert das am längsten)")
    encode_missing(news["title"].tolist())
    if online:
        say("Lücke zwischen Archiven und heute schließen")
        listings.update()
        for w in refresh.update_all(everything=True):
            say(f"Achtung: {w}")
        if not bitcoin.FILE.exists():
            say("Bitcoin-Kurse vor dem ersten Fonds")
            bitcoin.build()
    say("fertig. Weiter mit: python scripts/run_backtest.py")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nur-bauen", action="store_true", help="nichts herunterladen")
    a = ap.parse_args()
    machine.stay_in_background()
    if not a.nur_bauen:
        download()
    try:
        with jobs.alone():                             # the bot must not read or write the same files meanwhile
            build(online=not a.nur_bauen)
    except jobs.Busy as e:
        sys.exit(f"Abgebrochen: {e}. Bitte noch einmal starten, wenn er fertig ist.")


if __name__ == "__main__":
    main()
