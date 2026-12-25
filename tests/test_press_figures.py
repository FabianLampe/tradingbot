"""The figures in the tables of a press release, however the table was torn apart when it was stored."""
import pandas as pd
import pytest

from src.explain import press_figures as pf

TORN = "Three Months Ended\nMarch 31,\n2015\n2014\nNet sales\n$\n1,200\n$\n1,000\n20\n%\nNet income (loss)\n$\n(1.5\n)\n$\n41.0\n"
WHOLE = "Three Months Ended March 31, | 2015 | 2014\nNet sales\n$ | 1,200 | $ | 1,000 | 20 | %\nNet income (loss)\n$ | (1.5 | ) | $ | 41.0\n"


@pytest.mark.parametrize("text", [TORN, WHOLE])
def test_same_figures_whether_the_table_is_torn_or_not(text):
    assert pf.figures(text) == {"sales_now": 1200, "sales_ago": 1000, "profit_now": -1.5, "profit_ago": 41}


def test_older_year_first():
    assert pf.figures("Year Ended December 31,\n2014 | 2015\nNet sales\n90 | 100\n") == {"sales_now": 100, "sales_ago": 90}


def test_five_quarters_in_a_row():
    head = "Mar 31, 2015 | Dec 31, 2014 | Sep 30, 2014 | Jun 30, 2014 | Mar 31, 2014\n"
    assert pf.figures(head + "Net income\n50 | 49 | 48 | 47 | 40\n") == {"profit_now": 50, "profit_ago": 40}


def test_how_many_months_the_cash_flow_covers():
    text = "Three Months Ended June 30, | 2015 | 2014\nNet income\n5 | 4\nCash Flows\nSix Months Ended June 30, | 2015 | 2014\n" \
           "Net cash provided by operating activities\n30 | 22\n"
    got = pf.figures(text)
    assert (got["cash_now"], got["cash_ago"], got["cash_months"]) == (30, 22, 6)


def test_sentences_are_no_figures():
    assert pf.figures("Net sales rose 5% to $1,200 million in 2015 from $1,140 million in 2014.\nNet income\nper share details follow\n") == {}


def test_every_text_is_read_once(tmp_path, monkeypatch):
    monkeypatch.setattr(pf, "TABLE", tmp_path / "figures.parquet")
    monkeypatch.setattr(pf.press_releases, "DIR", tmp_path)
    pd.DataFrame({"accession_no": ["a", "b"], "text": [TORN, "nothing"]}).to_parquet(tmp_path / "2015_001.parquet")
    d = pf.of(pd.Series(["b", "missing", "a"]), [2015], workers=1)
    assert d["accession_no"].tolist() == ["b", "missing", "a"] and d["sales_now"].isna().tolist() == [True, True, False]
    monkeypatch.setattr(pf, "ProcessPoolExecutor", None)                # would fail if anything were read again
    assert pf.of(pd.Series(["a", "missing"]), [2015])["sales_now"].tolist()[0] == 1200


def test_texts_of_2026_come_from_the_list_of_events(tmp_path, monkeypatch):
    monkeypatch.setattr(pf, "TABLE", tmp_path / "figures.parquet")
    monkeypatch.setattr(pf.press_releases, "DIR", tmp_path)
    monkeypatch.setattr(pf.press_releases, "LIST", tmp_path / "list.parquet")
    pd.DataFrame({"accession_no": ["a", "b"], "exhibit_text": [WHOLE, None]}).to_parquet(tmp_path / "list.parquet")
    d = pf.of(pd.Series(["a", "b"]), range(2022, 2027), workers=1)
    assert d["sales_now"].tolist()[0] == 1200 and d["sales_now"].isna().tolist() == [False, True]
