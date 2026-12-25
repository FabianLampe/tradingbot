"""Press releases: the right document, readable text, and no collision with the daily run."""
from datetime import datetime

from src.data import press_releases as pr

LONG = "Revenue rose while the company lowered its outlook for the year. " * 6


def filing(*docs):
    return b"".join(f"<DOCUMENT>\n<TYPE>{k}\n<SEQUENCE>1\n<TEXT>\n{t}\n</TEXT>\n</DOCUMENT>\n".encode() for k, t in docs)


def test_takes_the_press_release_not_the_form():
    f = filing(("8-K", "<html><body><p>Form " + LONG + "</p></body></html>"), ("EX-99.1", f"<html><p>{LONG}</p></html>"))
    kind, text = pr.pick(f)
    assert kind == "EX-99.1" and text.startswith("Revenue rose")


def test_form_itself_if_nothing_is_attached():
    assert pr.pick(filing(("8-K", LONG)))[0] == "8-K"
    assert pr.pick(b"nothing") == ("", "")


def test_tables_and_paragraphs_stay_readable():
    t = pr.to_text("<html><p>Sales <b>up</b> 5%</p><!-- x --><table><tr><td>EPS</td><td></td><td>2.01</td></tr></table></html>")
    assert t.splitlines()[0] == "Sales up 5%" and "EPS | 2.01" in t


def test_old_text_files():
    assert pr.to_text("<PAGE>\nNET SALES   10\n<TABLE>\n<C>\nEPS  1") == "NET SALES 10\n\nEPS 1"


def test_stops_reading_after_the_attachment():
    f = filing(("8-K", "a"), ("EX-99.1", "b"))
    assert pr.complete(f) and not pr.complete(f[:-15])


def test_waits_for_the_daily_run(tmp_path, monkeypatch):
    log = tmp_path / "bot.log"
    monkeypatch.setattr(pr, "BOT_LOG", log)
    now = datetime(2026, 12, 23, 14, 40)
    assert not pr.bot_is_loading(now)
    log.write_text("2026-12-23 14:31:00 Morgenlauf gestartet\n2026-12-23 14:32:00 Kurse\n", encoding="utf-8")
    assert pr.bot_is_loading(now)
    assert not pr.bot_is_loading(datetime(2026, 12, 23, 16, 0))
    log.write_text("2026-12-23 14:31:00 Morgenlauf gestartet\n2026-12-23 14:35:00 Morgenlauf fertig\n", encoding="utf-8")
    assert not pr.bot_is_loading(now)
