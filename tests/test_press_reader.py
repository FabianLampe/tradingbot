"""The model must not see who is speaking or when, and must see what matters."""
import pandas as pd

from src.explain import press_reader as q
from src.runtime import reading

TEXT = """Contact: Jane Roe 412-555-0100
KENNAMETAL ANNOUNCES RECORD RESULTS
LATROBE, Pa., (April 28, 2011) Kennametal Inc. (NYSE: KMT) today reported sales of $2,011 million for 2011, compared with 2010.
Carlos Cardoso, Chairman, President and Chief Executive Officer said, "In 2012, Kennametal will grow." KMT rose.
"""


def test_hides_company_people_place_and_years():
    t = q.prepare(TEXT, ["KENNAMETAL INC"], ["KMT"], 2011)
    for secret in ("ennametal", "KENNAMETAL", "KMT", "Cardoso", "Jane", "LATROBE", " 2011", "2010", "2012"):
        assert secret not in t, secret
    assert "$2,011 million" in t and "Y0" in t and "Y-1" in t and "Y+1" in t


def test_common_words_are_not_hidden():
    t = q.mask("First quarter sales of Target rose. First Energy Corp (NYSE: FE) grew.", ["First Energy Corp"], ["FE"], 2015)
    assert t.startswith("First quarter sales")


def test_keeps_the_outlook_behind_the_beginning():
    line = "The company now expects full-year earnings of $2.75 to $2.85 per share, up from $2.50 before."
    t = q.shorten("Sales rose in all regions of the business.\n" * 250 + line)
    assert len(t) < q.HEAD + q.MORE + 50 and line in t


def test_a_run_can_be_continued(tmp_path, monkeypatch):
    monkeypatch.setattr(reading, "ANSWERS", tmp_path / "answers")
    monkeypatch.setattr(reading, "STATE", tmp_path / "state.txt")
    monkeypatch.setattr(reading, "PART", 2)
    monkeypatch.setattr(reading.training, "STOP", tmp_path / "stop")
    monkeypatch.setattr(reading, "worth_it", lambda d, learning: d)
    monkeypatch.setattr(reading, "learn", lambda log: None)
    monkeypatch.setattr(reading, "busy", lambda: None)
    monkeypatch.setattr(reading.analyst, "unload", lambda: None)
    reg = pd.DataFrame({"cik": ["0000000001"], "name": ["Acme Inc"]}, index=pd.Index(["ACM"], name="symbol"))
    monkeypatch.setattr(reading.us_universe, "registry", lambda: reg)
    ids = [f"a{i}" for i in range(5)]
    monkeypatch.setattr(reading, "to_read", lambda: pd.DataFrame({"accession_no": ids, "cik": "0000000001", "year": 2015}))
    texts = pd.DataFrame({"accession_no": ids, "cik": "1", "known_at": pd.Timestamp("2015-02-01", tz="UTC"), "text": "Sales rose. " * 40})
    monkeypatch.setattr(reading, "texts_of", lambda y, w: texts[texts["accession_no"].isin(w)])
    monkeypatch.setattr(reading.press_reader, "read", lambda t: {"results": True, "sales": 1})
    assert reading.run(limit=2, log=lambda s: None) == 2
    assert reading.run(log=lambda s: None) == 3 and reading.finished() == set(ids)


def test_periods_are_no_places():
    t = q.mask("Three Months Ended June 30\nSix Mos. Ended June 30, 2011\nAs of March 31, 2011", [], [], 2011)
    assert t == "Three Months Ended June 30\nSix Mos. Ended June 30, Y0\nAs of March 31, Y0"
