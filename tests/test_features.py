"""What goes into the model. The daily run keeps less in memory than the backtest, the numbers have to be the same."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.data import calendar, news_archive
from src.explain import reasons
from src.features import model_input, news_features, panel
from src.features.text_encoder import EMB_DIM, EncodedStore
from src.features.text_rules import PATTERNS, rule_bits
from src.model.table import Table, rank_gpu
from src.storage import db

same = lambda a, b: np.array_equal(a, b, equal_nan=True)


@pytest.fixture(scope="module")
def features() -> dict[str, np.ndarray]:
    """Four invented signals with gaps for 60 companies over 200 days."""
    g = np.random.default_rng(4)
    v = {k: g.normal(size=(200, 60)).astype(np.float32).round(1) for k in ("beta", "res_5", "off_high", "tone_5")}
    return {k: np.where(g.random(x.shape) < 0.1, np.float32("nan"), x) for k, x in v.items()}


@pytest.fixture(scope="module")
def tradable() -> np.ndarray:
    return np.random.default_rng(1).random((200, 60)) < 0.3


def test_saving_memory_does_not_change_a_feature(features, tradable):
    small = model_input.Compact(tradable, {"res_5", "off_high"}, whole=("beta", "res_5"))
    small.update(features)
    assert set(small) == {"beta", "res_5", "off_high"} and all(same(small[k], features[k]) for k in ("beta", "res_5"))
    small.release()
    assert set(small) == {"res_5", "off_high"}
    for k in small:
        assert same(small[k][tradable], features[k][tradable]) and same(small[k][-1], features[k][-1])
        assert np.isnan(small[k][:-1][~tradable[:-1]]).all()
    assert sum(v.nbytes for v in small.data.values()) < 0.35 * 2 * features["res_5"].nbytes


def test_the_daily_run_keeps_every_feature_the_texts_quote(market, signal):
    asked = set()

    class Asked(dict):
        def __missing__(self, name):
            asked.add(name)
            return np.zeros(market.shape, np.float32)

    reasons.facts(SimpleNamespace(m=market, feats=Asked(), ivol=signal[2], beta=signal[2]), 300)
    assert asked == set(reasons.FACTS)


def test_ranks_are_the_same_with_and_without_the_gaps(features, tradable):
    small = model_input.Compact(tradable, set(features))
    small.update(features)
    t, j = np.nonzero(tradable)
    for k in ("res_5", "off_high"):
        want = panel.rank_rows(features[k], tradable)[t, j]
        for f in (features, small):
            assert Table(f, tradable, t, j).column(k) == pytest.approx(want, abs=1e-6)


def test_ranks_of_many_years_are_put_together_again():
    g = np.random.default_rng(2)
    x, ok = g.normal(size=(2300, 12)).astype(np.float32).round(1), g.random((2300, 12)) < 0.8
    assert rank_gpu(x, ok) == pytest.approx(panel.rank_rows(x, ok), abs=1e-6)


def test_a_company_without_prices_is_left_out(monkeypatch):
    days = calendar.trading_days(panel.FIRST_DAY, "2012-06-29")
    price = lambda p, n: pd.DataFrame({k: np.full(n, p) for k in ("open", "high", "low", "close", "adj_close", "volume")}, index=days[-n:])
    files = {"SPY": price(100.0, len(days)), "C": price(3.0, 90), "A": price(1.0, len(days)), "NEW": price(9.0, 59)}

    def read(symbol):
        if symbol not in files:
            raise FileNotFoundError
        return files[symbol]

    monkeypatch.setattr(panel.db, "read_prices", read)
    monkeypatch.setattr(panel.us_universe, "registry", lambda: pd.DataFrame(
        {"cik": "1", "sector": ["Y", "X", "X", "Z"], "industry": "I"}, index=["C", "B", "A", "NEW"]))        # there is no file for B
    monkeypatch.setattr(panel.universe, "membership_mask", lambda days, ids: pd.DataFrame(False, days, ids))
    monkeypatch.setattr(panel, "select_universe", lambda m, cik: np.isfinite(m.ac))
    m = panel.load_market("2012-06-29")
    assert m.ids == ["A", "C"] and [m.sector_names[s] for s in m.sector] == ["X", "Y"]
    assert (m.ac[:, 0] == 1).all() and np.isnan(m.ac[:-90, 1]).all() and (m.ac[-90:, 1] == 3).all()
    # Another layout in memory adds up in another order: that moves the last digits of every score.
    assert all(getattr(m, k).flags.c_contiguous for k in ("ao", "ac", "px", "dvol", "hi", "lo"))


# ------------------------------------------------------------- headlines ----

@pytest.fixture
def store(tmp_path) -> SimpleNamespace:
    """1,000 encoded headlines in three files."""
    g = np.random.default_rng(5)
    keys = g.permutation(10_000)[:1000].astype(np.int64)
    tone, emb = g.random((1000, 3)).astype(np.float16), g.normal(size=(1000, EMB_DIM)).astype(np.float16)
    for i, (a, b) in enumerate(((0, 300), (300, 301), (301, 1000))):
        np.savez(tmp_path / f"shard_{i:04d}.npz", keys=keys[a:b], tone=tone[a:b], emb=emb[a:b])
    return SimpleNamespace(keys=keys, tone=tone, emb=emb, read=EncodedStore(tmp_path))


def test_encoded_headlines_are_found_in_their_files(store, tmp_path):
    want = np.random.default_rng(6).integers(0, 1000, 3000)                    # any order, some of them twice
    pos = store.read.locate(store.keys[want])
    assert np.array_equal(store.read.vectors(pos), store.emb[want]) and np.array_equal(store.read.tone[pos], store.tone[want])
    assert store.read.locate(np.array([-7, 10_001])).tolist() == [-1, -1]
    empty = EncodedStore(tmp_path / "nothing")
    assert len(empty) == 0 and empty.locate(np.array([1])).tolist() == [-1] and empty.vectors(np.empty(0, np.int64)).shape == (0, EMB_DIM)


def test_texts_are_loaded_only_where_they_are_read(monkeypatch, tmp_path):
    days = calendar.trading_days("2026-09-01", "2026-12-22")
    rows = [("A", "2026-09-10", "Apple opens a new store"), ("A", "2026-09-10", "Apple price target raised to $60 from $50"),
            ("OTHER", "2026-12-21", "Not one of our companies"), ("B", "2026-12-21", "Boeing opens a new plant"),
            ("B", "2026-12-23", "Too late for the last day"), ("A", "2026-08-01", "Before the first day")]
    d = pd.DataFrame(rows, columns=["symbol", "known_at", "title"]).assign(
        key=range(6), publisher="x.com", source="feed", date_only=False, n_tags=np.int16(1))
    d["known_at"] = pd.to_datetime(d["known_at"] + " 12:00", utc=True)
    monkeypatch.setattr(news_archive, "ARCHIVE", tmp_path / "archive.parquet")
    db.save(d.assign(flags=rule_bits(d["title"])), news_archive.ARCHIVE)
    n = news_features.company_news(SimpleNamespace(days=days, ids=["A", "B"]))
    assert n["key"].tolist() == [0, 1, 3] and n["j"].tolist() == [0, 0, 1] and days[n["t"]].strftime("%d.%m.").tolist() == ["10.09.", "10.09.", "21.12."]
    assert n["title"].fillna("-").tolist() == ["-", rows[1][2], rows[3][2]] and n["publisher"].fillna("-").tolist() == ["-", "-", "x.com"]


def test_headlines_are_added_up_in_batches(store, monkeypatch):
    """Only the days still open are on the graphics card. No headline may get lost in between."""
    g = np.random.default_rng(8)
    n = 2000
    news = pd.DataFrame({"key": store.keys[g.integers(0, 1000, n)], "t": np.sort(g.integers(0, 40, n)) + g.integers(0, 3, n),
                         "j": g.integers(0, 20, n), "n_tags": g.integers(1, 12, n).astype(np.int16), "flags": np.int32(0), "title": "x"})
    m = SimpleNamespace(ids=list(range(20)))
    whole = news_features.aggregate(m, news, store.read)
    monkeypatch.setattr(news_features, "BATCH", 70)
    parts = news_features.aggregate(m, news, store.read)
    d = news[news["n_tags"] <= news_features.MAX_TAGS]
    row = pd.Series(np.arange(1000), index=store.keys)[d["key"]].to_numpy()
    w = 1 / np.sqrt(d["n_tags"].to_numpy())
    mean = pd.DataFrame(store.emb[row] * w[:, None]).groupby([d["t"].to_numpy(), d["j"].to_numpy()]).sum()
    mean = mean.div(pd.Series(w).groupby([d["t"].to_numpy(), d["j"].to_numpy()]).sum(), axis=0)
    for nd in (whole, parts):
        assert list(zip(nd.t, nd.j)) == list(mean.index) and nd.count.sum() == len(d) and nd.flags.shape == (len(mean), len(PATTERNS))
        assert nd.emb == pytest.approx(mean.to_numpy(), abs=2e-3)
