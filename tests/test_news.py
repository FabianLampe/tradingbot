"""Reading headlines."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src import machine
from src.data import insiders, news_archive, news_live, sec_events
from src.features import news_features, text_rules
from src.features.text_rules import labels, rule_bits, target_move
from src.storage import db


@pytest.mark.parametrize("title, move, label", [
    ("Evercore ISI Adjusts Price Target on Monster Beverage to $52 From $95", 52 / 95 - 1, ["Kursziel gesenkt"]),
    ("Stifel Adjusts BRP Price Target to CA$88 From CA$68, Maintains Buy Rating", 88 / 68 - 1, ["Kursziel erhöht"]),
    ("Nvidia price target raised from $1,000 to $1,200 at KeyBanc", 0.2, ["Kursziel erhöht"]),
    ("Price Target Unchanged at $50 From $50", 0.0, []),
    ("Barclays Raises Price Target on Apple to $250", np.nan, ["Kursziel erhöht"]),
    ("Oil falls to $52 from $95", np.nan, []),
    (None, np.nan, [])])
def test_price_targets_are_read_by_their_numbers(title, move, label):
    assert target_move([title])[0] == pytest.approx(move, nan_ok=True)
    assert labels(rule_bits(pd.Series([title]))[0]) == label


def test_a_cut_target_is_bad_news_even_if_the_language_model_likes_it():
    titles = ["UBS Adjusts Price Target on Old Dominion to $90 From $100", "UBS Adjusts Price Target on Old Dominion to $150 From $100",
              "Morgan Stanley Downgrades Ally to Equalweight From Overweight, Adjusts PT to $44 From $43", "Company opens new plant"]
    news = pd.DataFrame({"title": titles, "flags": rule_bits(pd.Series(titles))})
    store = SimpleNamespace(tone=np.tile(np.array([[0.9, 0.1, 0.0]], np.float32), (4, 1)))       # always "good"
    tone = news_features.headline_tone(news, store, np.arange(4))
    assert tone == pytest.approx([-0.5, 1.0, 1 / 43 / 0.2 - 1, 0.8], abs=1e-4)


def test_every_rule_has_a_german_label():
    assert set(text_rules.PATTERNS) == set(text_rules.LABELS_DE)


def test_the_retailer_target_is_not_a_price_target():
    titles = pd.Series(["Target raises wages for store workers", "Target cuts prices", "Citi raises price target on Target to $150", "Target cuts prices"])
    bits = rule_bits(titles, pd.Series(["TGT", "TGT", "TGT", "KR"]))
    assert [labels(b) for b in bits] == [[], [], ["Kursziel erhöht"], ["Kursziel gesenkt"]]       # only headlines about TGT are treated differently


# ---------------------------------------------------- collecting news every day ----

def headlines(*rows) -> pd.DataFrame:
    """(company, title, time) as they come from the feed."""
    d = pd.DataFrame(rows, columns=["symbol", "title", "known_at"])
    return d.assign(known_at=pd.to_datetime(d["known_at"], utc=True), link="", publisher="x.com")


@pytest.fixture
def archive(monkeypatch, tmp_path):
    monkeypatch.setattr(news_archive, "ARCHIVE", tmp_path / "archive.parquet")
    monkeypatch.setattr(news_live, "LIVE", tmp_path / "live.parquet")
    d = headlines(("A", "An old headline", "2026-11-01 12:00")).assign(key=1, date_only=False, source="old", n_tags=np.int16(1), flags=np.int32(0))
    db.save(d[[*news_archive.COLUMNS, "n_tags", "flags"]], news_archive.ARCHIVE)
    return lambda: pd.read_parquet(news_archive.ARCHIVE)


def test_a_repeated_headline_is_news_again_after_five_days(archive):
    title = "Company A raises its dividend"
    for at, new in (("2026-12-01 12:00", 1), ("2026-12-01 12:00", 0), ("2026-12-04 12:00", 0), ("2026-12-08 12:00", 1)):
        assert news_live.store(headlines(("A", title, at))) == new
    assert len(archive()) == 3 and len(pd.read_parquet(news_live.LIVE)) == 2


def test_companies_of_one_article_are_counted_across_the_runs_of_a_day(archive):
    news_live.store(headlines(("A", "Ten stocks to watch", "2026-12-01 12:00"), ("B", "Ten stocks to watch", "2026-12-01 12:00")))
    news_live.store(headlines(("C", "Ten stocks to watch", "2026-12-01 12:00")))                  # found by a later run
    d = archive()
    assert d.loc[d["title"] == "Ten stocks to watch", "n_tags"].tolist() == [3, 3, 3]


def test_a_blocked_sec_is_not_taken_for_no_news(monkeypatch):
    def refused():
        raise news_live.requests.HTTPError("403")
    monkeypatch.setattr(news_live.time, "sleep", lambda s: None)
    monkeypatch.setattr(news_live.requests, "get", lambda *a, **k: SimpleNamespace(status_code=403, text="", raise_for_status=refused))
    with pytest.raises(news_live.requests.HTTPError):
        news_live._current_filers("8-K", pd.Timestamp.now(tz="UTC"))


def test_the_time_of_a_report_is_read_as_utc(monkeypatch, tmp_path):
    monkeypatch.setattr(sec_events, "CIK_FILE", tmp_path / "cik.csv")
    db.save(pd.DataFrame([["A", "1"]], columns=["symbol", "cik"]), sec_events.CIK_FILE)
    stamps = ["2026-12-01T12:30:05.000Z", "2099-01-01T00:00:00.000Z"]
    page = {"form": ["8-K", "8-K"], "items": ["2.02,9.01", "8.01"], "accessionNumber": ["0-1", "0-2"], "acceptanceDateTime": stamps, "primaryDocument": ["a", "b"]}
    monkeypatch.setattr(sec_events, "_filings", lambda *a: iter([page]))
    d = sec_events.fetch_recent(["A"], pd.Timestamp("2026-11-30")).set_index("item")["known_at"]
    assert d["2.02"] == pd.Timestamp("2026-12-01 12:30:05", tz="UTC")                              # 7:30 in New York, before the decision
    assert d["8.01"] <= pd.Timestamp.now(tz="UTC")                                                # never in the future


def test_an_unreadable_insider_report_is_fetched_again(monkeypatch, tmp_path):
    for name in ("TABLE", "READ", "CIK_FILE"):
        monkeypatch.setattr(insiders, name, tmp_path / f"{name}.x")
    row = {"cik": "0000000001", "filed": pd.Timestamp("2026-12-01"), "owner": "9", "role": "officer", "code": "P", "shares": 1.0, "value": 1.0}
    insiders.save(pd.DataFrame([row | {"accession_no": "old"}]))
    pd.DataFrame({"cik": ["0000000001"]}).to_csv(insiders.CIK_FILE, index=False)
    index = {pd.Timestamp("2026-12-01"): "a/bad.txt", pd.Timestamp("2026-12-02"): "a/good.txt"}
    monkeypatch.setattr(insiders, "_daily_index", lambda day, ciks: [("0000000001", index[day])] if day in index else [])
    monkeypatch.setattr(insiders.time, "sleep", lambda s: None)
    monkeypatch.setattr(insiders, "parse_form4", lambda text, acc, day: [row | {"filed": day, "accession_no": acc}])
    broken, asked = {"bad"}, []

    class Http:
        headers: dict = {}

        def get(self, url, timeout):
            asked.append(url.rsplit("/", 1)[1])
            return SimpleNamespace(status_code=503 if any(b in url for b in broken) else 200, text="")

    monkeypatch.setattr(insiders.requests, "Session", Http)
    assert insiders.update(pd.Timestamp("2026-12-03"), log=None) == 1 and set(insiders.load()["accession_no"]) == {"old", "good"}
    broken.clear()
    asked.clear()
    assert insiders.update(pd.Timestamp("2026-12-03"), log=None) == 1 and set(insiders.load()["accession_no"]) == {"old", "good", "bad"}
    assert asked == ["bad.txt"]                                                                   # the others are not read twice


def test_same_news_give_the_same_sums_every_time():
    """The graphics card used to add in a different order each time, which moved scores and could swap shares."""
    torch = pytest.importorskip("torch")
    g = torch.Generator().manual_seed(1)
    rows, where = torch.randn(200_000, 64, generator=g).to(machine.device()), torch.randint(0, 5_000, (200_000,), generator=g).to(machine.device())

    def once():
        with machine.fixed_order():
            return torch.zeros(5_000, 64, device=rows.device).index_add_(0, where, rows)

    first = once()
    assert all(torch.equal(first, once()) for _ in range(5))
    assert not torch.are_deterministic_algorithms_enabled()
