"""The button on the dashboard: start and stop the reader without losing anything."""
import time

import pandas as pd
import pytest

from src.explain import progress
from src.runtime import reading, training


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(training.config, "JOURNAL_DIR", tmp_path)
    monkeypatch.setattr(training, "STOP", tmp_path / "reading.stop")
    monkeypatch.setattr(training, "OUTPUT", tmp_path / "reading.log")
    monkeypatch.setattr(training, "SCRIPT", tmp_path / "reader.py")
    return tmp_path


def reader(folder, body):
    training.SCRIPT.write_text(f"""import sys, time
from pathlib import Path
sys.path.insert(0, {str(training.config.PROJECT_ROOT)!r})
from src.runtime import jobs
folder = Path({str(folder)!r})
{body}
""", encoding="utf-8")


def test_starts_and_stops(folder):
    reader(folder, """with jobs.alone(folder / "reading.lock"):
    end = time.time() + 60
    while not (folder / "reading.stop").exists() and time.time() < end:
        time.sleep(0.1)""")
    training.STOP.touch()                                    # left over from last time
    assert training.start() is None and progress.running(training.LOCK)
    assert training.start() is None                          # a second click does nothing
    assert training.stop() and not progress.running(training.LOCK)


def test_says_why_it_did_not_start(folder):
    reader(folder, "sys.exit('kaputt')")
    assert training.start() == "kaputt"


def test_a_request_to_stop_ends_a_pause(folder, monkeypatch):
    monkeypatch.setattr(reading, "STATE", folder / "state.txt")
    monkeypatch.setattr(reading, "busy", lambda: "Pause: Es läuft ein Spiel")
    monkeypatch.setattr(reading.analyst, "unload", lambda: None)
    training.STOP.touch()
    t = time.time()
    reading.wait_until_free()
    assert time.time() - t < 2


@pytest.fixture
def five_texts(folder, monkeypatch):
    monkeypatch.setattr(reading, "ANSWERS", folder / "answers")
    monkeypatch.setattr(reading, "STATE", folder / "state.txt")
    monkeypatch.setattr(reading, "worth_it", lambda d, learning: d)
    monkeypatch.setattr(reading, "learn", lambda log: None)
    monkeypatch.setattr(reading, "busy", lambda: None)
    monkeypatch.setattr(reading.analyst, "unload", lambda: None)
    reg = pd.DataFrame({"cik": ["0000000001"], "name": ["Acme Inc"]}, index=pd.Index(["ACME"], name="symbol"))
    monkeypatch.setattr(reading.us_universe, "registry", lambda: reg)
    ids = list("abcde")
    monkeypatch.setattr(reading, "to_read", lambda: pd.DataFrame({"accession_no": ids, "cik": "0000000001", "year": 2015}))
    texts = pd.DataFrame({"accession_no": ids, "cik": "1", "known_at": pd.Timestamp("2015-02-03"), "text": "Sales rose. " * 50})
    monkeypatch.setattr(reading, "texts_of", lambda y, w: texts[texts["accession_no"].isin(w)])
    return ids


def test_what_was_read_before_the_stop_is_stored(five_texts, monkeypatch):
    seen = []

    def read(text):
        seen.append(text)
        if len(seen) == 2:
            training.STOP.touch()
        return {"results": True, "sales": 1}
    monkeypatch.setattr(reading.press_reader, "read", read)
    assert reading.run(log=lambda s: None) == 2 and len(reading.finished()) == 2
    assert reading.STATE.read_text(encoding="utf-8").endswith("angehalten")
    training.clear()
    assert reading.run(log=lambda s: None) == 3 and reading.finished() == set(five_texts)


def test_says_so_when_the_language_model_is_back(five_texts, monkeypatch):
    said, answers = [], iter([{"results": True}, None, {"results": True}, {"results": True}, {"results": True}])
    monkeypatch.setattr(reading, "say", said.append)
    monkeypatch.setattr(reading.press_reader, "read", lambda text: next(answers))
    monkeypatch.setattr(reading.analyst, "available", lambda: False)
    monkeypatch.setattr(training, "rest", lambda seconds: None)
    assert reading.run(limit=4, log=lambda s: None) == 4
    assert said[:3] == ["liest", "wartet: Ollama antwortet nicht", "liest"]


def test_reads_in_the_order_of_the_list_not_from_january_on(five_texts, monkeypatch):
    mixed = [five_texts[i] for i in (3, 0, 4, 1, 2)]
    monkeypatch.setattr(reading, "to_read", lambda: pd.DataFrame({"accession_no": mixed, "cik": "0000000001", "year": 2015}))
    monkeypatch.setattr(reading.press_reader, "read", lambda text: {"results": True})
    reading.run(limit=5, log=lambda s: None)
    assert pd.read_parquet(reading.ANSWERS / "2015_0001.parquet")["accession_no"].tolist() == mixed


def test_does_not_wait_for_a_release_of_2026_without_a_text(tmp_path, monkeypatch):
    monkeypatch.setattr(reading.press_releases, "DIR", tmp_path)
    monkeypatch.setattr(reading.press_releases, "LIST", tmp_path / "list.parquet")
    pd.DataFrame({"accession_no": ["a", "b", "c"], "cik": "1", "knowledge_date": pd.Timestamp("2026-02-03", tz="UTC"),
                  "exhibit_text": ["Sales rose.", None, "not wanted"]}).to_parquet(tmp_path / "list.parquet")
    d = reading.texts_of(2026, {"a", "b"})
    assert d["accession_no"].tolist() == ["a", "b"] and d["text"].tolist() == ["Sales rose.", ""]
