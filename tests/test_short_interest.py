"""How many investors bet against a share: the reports, the features made of them and their voice in the ranking."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.data import calendar, short_interest, universe
from src.explain import reasons
from src.features import short_features
from src.model import ranking
from src.model.ranking import SELLERS, Ranking

HEAD = ["accountingYearMonthNumber", "symbolCode", "issueName", "marketClassCode", "currentShortPositionQuantity",
        "previousShortPositionQuantity", "averageDailyVolumeQuantity", "settlementDate"]
ROWS = [["20260831", "AAA", 'Acme "A" Corp', "NYSE", "1500", "1000", "200", "2026-08-31"], ["20260831", "NA", "Nano", "NNM", "7", "0", "9", "2026-08-31"],
        ["20260831", "ZZZZF", "Foreign", "OTC", "5", "5", "5", "2026-08-31"]]


@pytest.mark.parametrize("quoted", [False, True])
def test_old_and_new_reports_are_read_alike(quoted):
    """Since September 2026 every value is in quotation marks; before, a single one could be part of a name."""
    rows = [r if not quoted else [x.replace('"', '""') for x in r] for r in [HEAD, *ROWS]]
    if quoted:
        text = "\n".join("|".join(f'"{x}"' for x in r) for r in rows)
    else:
        text = "\n".join("|".join(r) for r in rows).replace('Acme "A" Corp', '"Acme Corp')
    d = short_interest.parse(text)
    assert d.to_dict("records") == [{"symbol": "AAA", "short": 1500, "before": 1000, "volume": 200},
                                    {"symbol": "NA", "short": 7, "before": 0, "volume": 9}]              # nothing traded over the counter


def test_reports_are_made_on_the_15th_and_at_the_end_of_the_month():
    days = [str(d.date()) for d in short_interest.settlement_days("2021-11-20", "2022-01-31")]
    assert days == ["2021-11-30", "2021-12-15", "2021-12-31", "2022-01-14", "2022-01-31"]                # 15 January was a Saturday
    # published on the seventh trading day after 30 November (9 December), used two later
    assert short_interest.usable_from("2021-11-30") == pd.Timestamp("2021-12-13")


def test_only_missing_reports_are_fetched_and_none_before_its_time(tmp_path, monkeypatch):
    monkeypatch.setattr(short_interest, "FILE", tmp_path / "short.parquet")
    monkeypatch.setattr(short_interest, "FIRST", pd.Timestamp("2026-10-30"))
    asked, today = [], ["2026-12-10"]
    monkeypatch.setattr(calendar, "next_open", lambda now=None: pd.Timestamp(today[0]))
    monkeypatch.setattr(short_interest, "download", lambda day: asked.append(day) or pd.DataFrame(
        {"symbol": ["A"], "short": [1], "before": [1], "volume": [1], "day": [day]}))
    assert short_interest.load().empty
    short_interest.update(lambda m: None)
    assert sorted(asked) == [pd.Timestamp("2026-10-30"), pd.Timestamp("2026-11-13")]                     # 30 November counts from the 11th on
    today[0] = "2026-12-11"
    short_interest.update(lambda m: None)
    short_interest.update(lambda m: None)
    assert asked[2:] == [pd.Timestamp("2026-11-30")] and short_interest.load()["day"].nunique() == 3


def test_half_a_report_is_refused(monkeypatch):
    text = "\n".join("|".join(r) for r in [HEAD, *ROWS])
    monkeypatch.setattr(short_interest.requests, "get", lambda *a, **k: SimpleNamespace(content=text.encode(), raise_for_status=lambda: None))
    with pytest.raises(ValueError, match="unvollständig"):
        short_interest.download(pd.Timestamp("2026-08-31"))


DAYS = calendar.trading_days("2021-01-04", "2021-04-30")


def features(rows, ids, shares):
    """`rows`: (day, ticker, short, before, volume); returns the three tables."""
    m = SimpleNamespace(days=DAYS, ids=ids, shape=(len(DAYS), len(ids)))
    table = pd.DataFrame(rows, columns=["day", "symbol", "short", "before", "volume"]).astype({"day": "datetime64[ns]"})
    out = {}
    short_features.short_features(m, np.broadcast_to(np.array(shares, float), m.shape), out, table)
    return out


def test_a_report_counts_from_the_ninth_trading_day_on_and_not_forever():
    day = pd.Timestamp("2021-01-15")
    f, s = features([(day, "A", 2e6, 1e6, 5e5)], ["A"], [1e7]), int(DAYS.searchsorted(day))
    for name, value in (("short_part", 0.2), ("short_days", 4.0), ("short_change", 0.1)):
        v = f[name][:, 0]
        assert np.isnan(v[:s + 9]).all() and v[s + 9:s + 9 + 31] == pytest.approx(value) and np.isnan(v[s + 9 + 31:]).all()


def test_impossible_numbers_are_left_out():
    day = "2021-01-15"
    f = features([(day, "A", 9e6, 1e6, 5e5), (day, "B", 1e6, 1e6, 10), (day, "C", 1e6, 0, 1e5)], ["A", "B", "C"], [5e6, 1e7, np.nan])
    last = {k: v[-60:].max(axis=0) for k, v in f.items()}                         # A: more than one and a half times all shares
    assert np.isnan(f["short_part"][:, 0]).all() and np.isnan(f["short_change"][:, 0]).all()
    assert np.isnan(f["short_days"][:, 1]).all() and np.nanmax(f["short_part"][:, 1]) == pytest.approx(0.1)       # B: hardly traded
    assert np.isnan(f["short_part"][:, 2]).all() and np.nanmax(f["short_days"][:, 2]) == 10 and len(last) == 3    # C: unknown number of shares


def test_a_ticker_belongs_to_the_company_of_that_day(tmp_path, monkeypatch):
    path = tmp_path / "tickers.csv"
    path.write_text("ticker,symbol,since,until\nBBBY,BBBY.OLD,2011-12-23,2021-02-14\nBBBY,NXH,2011-12-23,\n", encoding="utf-8")
    monkeypatch.setattr(universe, "TICKERS", path)
    ids = ["BBBY.OLD", "BRK-B", "META", "NXH"]
    rows = [("2021-01-15", "BBBY", 1, 1, 1), ("2021-01-15", "BRKB", 2, 1, 1), ("2021-01-15", "FB", 3, 1, 1),
            ("2021-02-26", "BBBY", 4, 1, 1), ("2021-02-26", "UNKNOWN", 5, 1, 1)]
    d = short_features.owners(pd.DataFrame(rows, columns=["day", "symbol", "short", "before", "volume"]).astype({"day": "datetime64[ns]"}), ids)
    assert {(r.short, ids[r.j]) for r in d.itertuples()} == {(1, "BBBY.OLD"), (2, "BRK-B"), (3, "META"), (4, "NXH")}


def test_the_part_sold_short_is_remembered_while_a_company_pauses():
    v = np.array([[0.1], [np.nan], [0.3], *[[np.nan]] * 40], np.float32)
    assert short_features.sold_short({"short_part": v})[:, 0] == pytest.approx([0.1, 0.1, *[0.3] * 31, *[np.nan] * 10], nan_ok=True)


@pytest.fixture
def voice():
    """200 companies on three days: no report yet, everybody reported, half of them unknown."""
    rng = np.random.default_rng(4)
    part = np.vstack([np.full((1, 200), np.nan), np.tile(np.linspace(0.001, 0.4, 200), (2, 1))]).astype(np.float32)
    part[2, ::2] = np.nan
    ok = np.ones((3, 200), bool)
    ok[:, 7] = False
    slow = rng.normal(0, 1, (3, 200)).astype(np.float32)
    slow[~ok] = np.nan
    r = Ranking(slow, rng.normal(0, 1, (3, 200)).astype(np.float32), {"Trend": slow}, pd.DataFrame())
    return r, {"short_part": part, "short_days": part * 30, "short_change": np.where(np.isfinite(part), 0.0, np.nan).astype(np.float32)}, ok


def test_many_short_sellers_make_a_share_rank_worse(voice):
    r, feats, ok = voice
    q = ranking.with_short_sellers(r, feats, ok, 0.25)
    p = q.parts[SELLERS]
    assert (np.diff(p[1, ok[1]]) < 0).all() and np.nanstd(p[1]) == pytest.approx(0.25, rel=1e-4) and np.nanmean(p[1]) == pytest.approx(0, abs=1e-6)
    np.testing.assert_allclose(q.slow[1:, ok[1]], (r.slow + p)[1:, ok[1]])
    np.testing.assert_array_equal(q.slow[0], r.slow[0])                              # before the first report nothing changes
    assert np.isnan(p[0]).all() and np.isnan(q.slow[1, 7]) and r.parts.keys() == {"Trend"}
    unknown = p[2, np.arange(0, 200, 2)]
    assert np.nanstd(unknown) == 0 and p[2, 1] > unknown[0] > p[2, 199]                       # unknown counts as average
    assert reasons.contributions(q, 0)[SELLERS].tolist() == [0.0] * 200


def test_the_voice_of_the_short_sellers_in_words():
    v = pd.Series({"sold_short": 0.124, "cover": 6.4})
    assert reasons.phrase(SELLERS, False, v, []) == "viele wetten gegen die Firma (12,4 % der Aktien leerverkauft, Rückkauf würde 6 Tage dauern)"
    assert reasons.phrase(SELLERS, True, pd.Series({"sold_short": 0.008, "cover": 6.4}), []) == "wenige wetten gegen die Firma (0,8 % der Aktien leerverkauft)"
    assert reasons.phrase(SELLERS, False, pd.Series({"sold_short": np.nan, "cover": np.nan}), []) == "viele wetten gegen die Firma"
