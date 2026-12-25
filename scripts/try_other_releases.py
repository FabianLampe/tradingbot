"""A small trial: is it worth reading the other notices of the companies as well (contracts, takeovers, lawsuits ...)?

The analyst reads press releases with quarterly results only. Reading all others of the learning years would take the
graphics card about 40 hours. So a random part of them comes first. Everything here was fixed on 2026-12-25, before the
first text was read:

  what       reports to the SEC with item 7.01 or 8.01 but without results, of shares the bot could have traded that day,
             not on the day of the company's results nor on the days next to it. SIZE of them at random, 2013 to 2021.
             The hidden years 2022 to 2026 stay closed.
  answer     the language model names the kind of news, its effect for the shareholders (-2 to 2) and its size (0 to 3).
             Names and years are masked, as with the results.
  yardstick  effect times size against the return of the next 20 trading days, bought at the opening and compared with
             market and sector. Every notice counts the same. The big reading is worth it from LEAST_IC with a t-value of
             LEAST_T on. Otherwise the idea is dropped.

    python scripts/try_other_releases.py            draws the sample and loads its texts
    python scripts/try_other_releases.py --read     reads them once the training of the analyst is over, then judges
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import requests  # noqa: E402

import config  # noqa: E402
from src import machine  # noqa: E402
from src.data import calendar, press_releases, sec_events, us_universe  # noqa: E402
from src.explain import analyst, press_reader, progress  # noqa: E402
from src.model import press_exam, press_model as pm  # noqa: E402
from src.runtime import jobs, reading, training  # noqa: E402
from src.storage import db  # noqa: E402

SIZE, SEED = 6000, 11
FIRST = pd.Timestamp("2013-01-01")
LEAST_IC, LEAST_T = 0.03, 2.0
DIR = config.DATA_DIR / "raw" / "press_other"
SAMPLE, TEXTS, ANSWERS = DIR / "sample.parquet", DIR / "texts.parquet", DIR / "answers.parquet"
RESULT = pm.OUT / "other_releases.json"
PART = 200

KINDS = ["contract", "takeover", "sale", "product", "legal", "financing", "payout", "business", "talk", "other"]
SCHEMA = {"type": "object", "properties": {"kind": {"type": "string", "enum": KINDS}, "effect": {"type": "integer", "minimum": -2, "maximum": 2},
                                           "size": {"type": "integer", "minimum": 0, "maximum": 3}}, "required": ["kind", "effect", "size"]}
SYSTEM = """You read a notice a company published and fill in a short questionnaire. Report only what the text supports. Do not guess who the company is and do not predict its share price. Company and years are masked: Y0 is the year of publication, Y-1 the year before, Y+1 the next.
kind: what the notice is mainly about. contract = order, customer, partnership or licence; takeover = it buys or merges with another business, or is bought; sale = it sells a business or property; product = new product, study result or approval by an authority; legal = lawsuit, investigation, fine or settlement; financing = new debt, new shares or repayment; payout = dividend or buyback; business = sales, orders, costs or its own forecast; talk = presentation, conference or invitation; other = anything else.
effect: what the news means for the value of the company to its shareholders. -2 clearly worse, -1 somewhat worse, 0 neutral, routine or nothing new, 1 somewhat better, 2 clearly better.
size: how big the matter is compared with the whole company. 0 routine, 1 small, 2 clearly noticeable, 3 changes the company."""


def log(text: str) -> None:
    print(f"{datetime.now():%d.%m. %H:%M} {text}", flush=True)


def others(ev: pd.DataFrame, m, ok: np.ndarray) -> pd.DataFrame:
    """All notices worth asking for: one row each with symbol, decision day and its number `t`."""
    col = {s: i for i, s in enumerate(m.ids)}
    ev = ev[ev["symbol"].isin(col)]
    items = ev.groupby("accession_no")["item"].agg(set)
    d = ev.drop_duplicates(["accession_no", "symbol"])
    day = calendar.decision_day(d["known_at"], pd.Series(False, index=d.index), m.days)
    d = d[day.notna().to_numpy()]
    t, j = m.days.get_indexer(day.dropna()), d["symbol"].map(col).to_numpy()
    d = pd.DataFrame({"accession_no": d["accession_no"].to_numpy(), "symbol": d["symbol"].to_numpy(), "known_at": d["known_at"].to_numpy(),
                      "day": m.days[t], "t": t})[ok[t, j]].drop_duplicates("accession_no")
    results = d["accession_no"].map(lambda a: "2.02" in items[a]).to_numpy(bool)
    q = d.loc[results, ["symbol", "t"]].assign(at=lambda x: x["t"]).sort_values("t")
    d = d[~results & d["accession_no"].map(lambda a: bool(items[a] & {"7.01", "8.01"})).to_numpy(bool)].sort_values("t")
    near = pd.merge_asof(d, q, on="t", by="symbol", direction="nearest")
    return near[~((near["t"] - near["at"]).abs() <= 1)].drop(columns="at").sort_values("accession_no").reset_index(drop=True)


def sample() -> pd.DataFrame:
    if SAMPLE.exists():
        return pd.read_parquet(SAMPLE)
    p = pm.prices()                                       # ends with the learning years
    ev = sec_events.load()
    d = others(ev[ev["known_at"] < pd.Timestamp("2022-01-01", tz="UTC")], p.m, p.ok)
    d = d[(d["day"] >= FIRST) & (d["t"] < len(p.m.days) - pm.HORIZON)]
    log(f"{len(d)} andere Meldungen von 2013 bis 2021, davon {SIZE} zufällig gezogen")
    d = d.sample(SIZE, random_state=SEED).reset_index(drop=True)
    parts = [pd.read_parquet(f, columns=["accession_no", "cik"], filters=[("accession_no", "in", set(d["accession_no"]))])
             for f in sorted((sec_events.RAW / "items").glob("*.parquet"))]
    d = d.merge(pd.concat(parts).drop_duplicates("accession_no"), on="accession_no")
    DIR.mkdir(parents=True, exist_ok=True)
    db.save(d, SAMPLE)
    return d


def _add(rows: list[dict], path: Path) -> pd.DataFrame:
    new = pd.DataFrame(rows)
    d = pd.concat([pd.read_parquet(path), new], ignore_index=True) if path.exists() else new
    db.save(d, path)
    return d


def _left(d: pd.DataFrame, path: Path) -> pd.DataFrame:
    return d[~d["accession_no"].isin(pd.read_parquet(path, columns=["accession_no"])["accession_no"])] if path.exists() else d


def load() -> None:
    """The texts, at most 7 per second, never during a run of the bot."""
    d, pace = _left(sample(), TEXTS), press_releases.Pace()
    log(f"noch {len(d)} Texte zu laden")
    with ThreadPoolExecutor(6) as pool:
        for i in range(0, len(d), PART):
            while press_releases.bot_is_loading():
                time.sleep(30)
            part = d.iloc[i:i + PART]
            got = list(pool.map(lambda x: press_releases.fetch(*x, pace), zip(part["cik"], part["accession_no"])))
            rows = [{"accession_no": a, "kind": r[0], "text": r[1]} for a, r in zip(part["accession_no"], got) if r is not None]
            if not rows:
                log("Die SEC ist gerade nicht erreichbar. Später einfach neu starten.")
                return
            _add(rows, TEXTS)
            log(f"{min(i + PART, len(d))} von {len(d)} geladen")


def ask(prepared: str) -> dict | None:
    """The filled-in questionnaire, or None if there is no usable answer. Same options as the reader, so that the language
    model does not have to be loaded again."""
    try:
        r = requests.post(press_reader.URL, timeout=180, json={
            "model": analyst.MODEL, "stream": False, "format": SCHEMA, "think": False, "keep_alive": "3m",
            "options": {"temperature": 0, "seed": 1, "num_ctx": 5120, "num_predict": 200},
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prepared}]})
        r.raise_for_status()
        a = json.loads(r.json()["message"]["content"])
        return {"kind": a["kind"], "effect": max(-2, min(2, int(a["effect"]))), "size": max(0, min(3, int(a["size"])))} if a["kind"] in KINDS else None
    except (requests.RequestException, ValueError, KeyError, TypeError):
        return None


def training_over() -> bool:
    """The exam of the analyst comes first. It is over once it is calculated or the hidden years stay closed for good."""
    g, r = press_exam.load(press_exam.GATE), press_exam.load(press_exam.RESULT)
    return not progress.running(training.LOCK) and ((r is not None and "bot" in r) or (g is not None and not g["held"]))


def read(limit: int | None = None) -> None:
    while limit is None and not training_over():
        time.sleep(60)
    d, reg = sample().merge(pd.read_parquet(TEXTS, columns=["accession_no", "text"]), on="accession_no"), us_universe.registry()
    left, rows, looked = _left(d, ANSWERS).head(limit), [], 0.0
    log(f"noch {len(left)} Texte zu lesen")
    for i, x in enumerate(left.itertuples(), 1):
        if limit is None and time.time() - looked > reading.LOOK:
            if reading.busy():
                analyst.unload()
                while reading.busy():
                    time.sleep(20)
            looked = time.time()
        same = reg[reg["cik"] == reg.at[x.symbol, "cik"]]
        text = press_reader.prepare(x.text, list(same["name"]), list(same.index), x.known_at.year)
        a = ask(text) if len(text) > 200 else {"kind": "other", "effect": 0, "size": 0}
        while a is None and not analyst.available():
            log("Ollama antwortet nicht, neuer Versuch in einer Minute")
            time.sleep(60)
            a = ask(text)
        rows.append({"accession_no": x.accession_no, "ok": a is not None, **(a or {})})
        if len(rows) == PART or i == len(left):
            if limit is not None:                          # only a look at the answers, nothing is stored
                print(pd.DataFrame(rows).to_string())
                return
            _add(rows, ANSWERS)
            rows = []
            log(f"{i} von {len(left)} gelesen")
    analyst.unload()


def judge(d: pd.DataFrame, seed: int = 1) -> dict:
    """`d`: kind, effect, size, day and what happened. The numbers of the yardstick and some to look at."""
    d = d.assign(points=d["effect"].astype(float) * d["size"].astype(float))

    def even(points: np.ndarray, y: str) -> dict:
        m = press_exam.by_month(d["day"], points, d[y].to_numpy())
        mean, sure = press_exam.even(m["ic"], m["n"])
        return {"ic": mean, "t": sure, "months": int(len(m)), "notices": int(m["n"].sum())}

    main = even(d["points"].to_numpy(), f"y_{pm.HORIZON}")
    side = np.sign(d["points"])
    return {"rule": {"ic": LEAST_IC, "t": LEAST_T}, "main": main, "at_the_close": even(d["points"].to_numpy(), "late"),
            "mixed_up": even(np.random.default_rng(seed).permutation(d["points"].to_numpy()), f"y_{pm.HORIZON}"),
            "worth_reading_all": bool(main["ic"] >= LEAST_IC and main["t"] >= LEAST_T),
            "after": {n: {"notices": int((side == s).sum()), "ret": float(d.loc[side == s, f"ret_{pm.HORIZON}"].mean())} for n, s in (("good", 1), ("nothing", 0), ("bad", -1))},
            "kinds": {k: {"notices": int(len(g)), "good": float((g["points"] > 0).mean()), "bad": float((g["points"] < 0).mean())} for k, g in d.groupby("kind")}}


def result() -> dict:
    if RESULT.exists():
        return json.loads(RESULT.read_text(encoding="utf-8"))
    p = pm.prices()
    d = sample().merge(pd.read_parquet(ANSWERS), on="accession_no")
    d = d[d["ok"].astype(bool)].assign(j=lambda x: x["symbol"].map({s: i for i, s in enumerate(p.m.ids)}))
    known = d[["accession_no", "symbol", "known_at", "day", "t", "j"]]
    d = d[["accession_no", "kind", "effect", "size"]].merge(pm.happened(p, known), on="accession_no").merge(pm.happened_late(p, known), on="accession_no")
    r = {"made": f"{pd.Timestamp.now():%Y-%m-%d %H:%M}", **judge(d)}
    db.save_text(json.dumps(r, ensure_ascii=False, indent=1), RESULT)
    log(f"Zusammenhang {r['main']['ic']:+.3f} (t {r['main']['t']:.1f}): {'lohnt sich' if r['worth_reading_all'] else 'lohnt sich nicht'}")
    return r


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    machine.stay_in_background()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--read", action="store_true", help="liest und wertet aus, sobald das Training vorbei ist")
    ap.add_argument("--look", type=int, help="zeigt nur die Antworten zu so vielen Texten")
    arg = ap.parse_args()
    try:
        with jobs.alone(config.JOURNAL_DIR / "other_releases.lock", "Die Stichprobe läuft schon."):
            if arg.look:
                read(arg.look)
            else:
                load()
                if arg.read and not len(_left(sample(), TEXTS)):
                    read()
                    result()
    except jobs.Busy as e:
        print(e)
