"""Lets the language model read all press releases, over days, without getting in the way.

It pauses while a game or the bot's own daily run needs the graphics card. The texts come in random order over all
years that are loaded, so even a part of the answers says something about the whole period. No price is ever used here.
"""
from __future__ import annotations

import os
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import config
from src.data import press_releases, us_universe
from src.explain import analyst, press_reader
from src.explain.progress import ANSWERS, HIDDEN, LEARN
from src.runtime import training
from src.storage import db

LIST = config.NEWS_DIR / "press_to_read.parquet"
STATE = config.JOURNAL_DIR / "reading.txt"          # what it is doing right now, for the dashboard
COMPANIES = 1800                                    # most traded ones of a year or of the year before
PART = 100
LEARN_AFTER = 2000                                  # answers until the learner looks at them again
LOOK = 15                                           # seconds between two looks for a game
GAMES = {"league of legends.exe", "valorant-win64-shipping.exe", "cs2.exe", "fortniteclient-win64-shipping.exe", "gta5.exe",
         "gta5_enhanced.exe", "rocketleague.exe", "overwatch.exe", "minecraft.windows.exe", "robloxplayerbeta.exe"}


def _traded(symbol: str, cik: str) -> pd.DataFrame | None:
    path = config.DATA_DIR / "prices" / f"{symbol}.parquet"
    if not path.exists():
        return None
    p = pd.read_parquet(path, columns=["close", "volume"])
    v = (p["close"] * p["volume"]).groupby(pd.to_datetime(p.index).year).median()
    return pd.DataFrame({"cik": cik, "year": v.index, "value": v.to_numpy()})


def to_read() -> pd.DataFrame:
    """accession_no, cik, year of every press release worth reading, in a fixed random order. Made once."""
    if LIST.exists():
        return pd.read_parquet(LIST)
    reg = us_universe.registry().query("cik != ''")
    v = pd.concat([_traded(s, c) for s, c in reg["cik"].items()], ignore_index=True)
    v = v.groupby(["cik", "year"], as_index=False)["value"].max()
    v = v[v.groupby("year")["value"].rank(ascending=False) <= COMPANIES][["cik", "year"]]
    v = pd.concat([v, v.assign(year=v["year"] + 1)]).drop_duplicates()
    w = press_releases.wanted()
    w = w.assign(cik=w["cik"].str.zfill(10))[["accession_no", "cik", "year"]].merge(v, on=["cik", "year"])
    w = w[w["year"].isin([*LEARN, *HIDDEN])].sort_values("accession_no").sample(frac=1, random_state=7).reset_index(drop=True)
    db.save(w, LIST)
    return w


def game() -> str | None:
    """The game that is running: a known program, or anything started through Steam."""
    if os.name != "nt":
        return None
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam") as k:
            if winreg.QueryValueEx(k, "RunningAppID")[0]:
                return "Steam"
    except OSError:
        pass
    out = subprocess.run(["tasklist", "/fo", "csv", "/nh"], capture_output=True, text=True, errors="replace",
                         creationflags=subprocess.CREATE_NO_WINDOW).stdout.lower()
    return next((g for g in sorted(GAMES) if f'"{g}"' in out), None)


def busy() -> str | None:
    if press_releases.bot_is_loading():
        return "Pause: Der Bot macht gerade seinen täglichen Lauf"
    return "Pause: Es läuft ein Spiel" if game() else None


def say(text: str) -> None:
    STATE.write_text(f"{datetime.now():%Y-%m-%d %H:%M:%S}\n{text}", encoding="utf-8")


def wait_until_free() -> None:
    reason = busy()
    if not reason:
        return
    analyst.unload()                                # the memory of the graphics card at once
    while not training.stopping() and (reason := busy()):
        say(reason)
        training.rest(20)
    say("liest")


def finished() -> set[str]:
    return {a for p in ANSWERS.glob("*.parquet") for a in pd.read_parquet(p, columns=["accession_no"])["accession_no"]}


def texts_of(year: int, wanted: set[str]) -> pd.DataFrame:
    parts = []
    for p in sorted((press_releases.DIR).glob(f"{year}_*.parquet")):
        parts.append(pd.read_parquet(p, filters=[("accession_no", "in", wanted)]))
    if year >= 2026:                                # these came with the list of events, 1 % of them without a text
        d = pd.read_parquet(press_releases.LIST, columns=["accession_no", "cik", "knowledge_date", "exhibit_text"],
                            filters=[("accession_no", "in", wanted)]).fillna({"exhibit_text": ""})
        parts.append(d.rename(columns={"knowledge_date": "known_at", "exhibit_text": "text"}))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["accession_no", "cik", "known_at", "text"])


def worth_it(todo: pd.DataFrame, learning: bool) -> pd.DataFrame:
    """Only companies the bot could have traded that day: nothing can be learned from the others."""
    from src.model import press_exam, press_model
    known = set(press_model.outcomes()["accession_no"]) if learning else press_exam.worth_reading()
    return todo[todo["accession_no"].isin(known)]


def worth_reading(years) -> pd.DataFrame:
    todo = to_read()
    return worth_it(todo[todo["year"].isin(list(years))], set(years) <= set(LEARN))


def learn(log) -> None:
    """The reader must go on whatever happens here."""
    from src.model import press_model
    try:
        press_model.update(log)
    except Exception as e:  # noqa: BLE001
        log(f"Lernen fehlgeschlagen: {type(e).__name__}: {e}")


def run(years=LEARN, limit: int | None = None, log=print) -> int:
    ANSWERS.mkdir(parents=True, exist_ok=True)
    reg = us_universe.registry().query("cik != ''").reset_index().groupby("cik").agg(symbols=("symbol", list), names=("name", list))
    todo, learning = worth_reading(years), set(years) <= set(LEARN)
    done, count, rng, broken, looked = finished(), 0, np.random.default_rng(), 0, 0.0
    log(f"Lesen: {todo['accession_no'].isin(done).sum()} von {len(todo)} fertig")
    while (limit is None or count < limit) and not training.stopping():
        left = todo[~todo["accession_no"].isin(done)]
        if left.empty:
            log("Alles gelesen")
            if learning:
                learn(log)
            break
        # a year is drawn as often as it has unread texts; years not loaded yet are skipped
        batch, sizes = pd.DataFrame(), left.groupby("year").size()
        while batch.empty and len(sizes):
            year = int(rng.choice(sizes.index, p=sizes / sizes.sum()))
            ids = left.loc[left["year"] == year, ["accession_no"]]
            batch = ids.merge(texts_of(year, set(ids["accession_no"])), on="accession_no").head(PART)      # in the random order of the list
            sizes = sizes.drop(year)
        if batch.empty:
            say("wartet auf neue Texte")
            training.rest(120)
            continue
        say("liest")
        rows = []
        for x in batch.itertuples():
            if time.time() - looked > LOOK:
                wait_until_free()
                looked = time.time()
            if training.stopping():                     # what was read so far is stored below
                break
            who = reg.loc[x.cik.zfill(10)]
            text = press_reader.prepare(str(x.text or ""), who["names"], who["symbols"], x.known_at.year)
            a = press_reader.read(text) if len(text) > 200 else {"results": False}
            if a is None and not analyst.available():
                broken += 1
                log("Ollama antwortet nicht, neuer Versuch in einer Minute")
                say("wartet: Ollama antwortet nicht")
                if broken > 12 * 60:                    # nobody may be there to start it again during the night
                    raise RuntimeError("Ollama ist nicht erreichbar")
                training.rest(60)
                continue                            # this text is tried again later
            if broken:                              # Ollama is back
                say("liest")
            broken = 0
            rows.append({"accession_no": x.accession_no, "cik": x.cik.zfill(10), "known_at": x.known_at,
                         "version": press_reader.VERSION, "ok": a is not None, **(a or {})})
        if rows:
            number = 1 + max((int(p.stem.split("_")[1]) for p in ANSWERS.glob(f"{year}_*.parquet")), default=0)
            db.save(pd.DataFrame(rows), ANSWERS / f"{year}_{number:04d}.parquet")
            done |= {r["accession_no"] for r in rows}
            count += len(rows)
            if learning and not training.stopping() and len(done) % LEARN_AFTER < len(rows):   # over all runs, however short
                learn(log)
            log(f"{datetime.now():%d.%m. %H:%M} {year}: {len(rows)} gelesen, {sum(not r['ok'] for r in rows)} ohne Antwort, noch {len(left) - len(rows)}")
    analyst.unload()
    say("angehalten" if limit is not None or training.stopping() else "fertig")
    return count


def train(log=print) -> None:
    """Everything that is still to do, one after the other. What is done is skipped, so this can be stopped at any time
    and started again: read the learning years, the fresh check, read the hidden years, the one test."""
    from src.model import press_exam
    run(LEARN, log=log)
    if training.stopping():
        return
    say("rechnet die Gegenprobe")
    if not press_exam.gate(log)["held"]:
        say("Die Gegenprobe hat nicht gehalten, die versteckten Jahre bleiben zu")
        return
    run(HIDDEN, log=log)
    if training.stopping():
        return
    say("rechnet die Prüfung")
    press_exam.run(len(set(worth_reading(HIDDEN)["accession_no"]) - finished()), log)
    wait_until_free()
    if training.stopping():
        return
    say("rechnet nach, was der Bot damit verdient hätte")
    press_exam.run_in_the_bot(log)
    say("fertig")
