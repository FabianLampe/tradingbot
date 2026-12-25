"""The progress page counts what is on disk."""
import os

import pandas as pd

from src.explain import progress


def write(folder, name, n, at):
    folder.mkdir(exist_ok=True)
    pd.DataFrame({"x": range(n)}).to_parquet(folder / name)
    os.utime(folder / name, (at, at))


def test_counts_files_and_measures_speed(tmp_path, monkeypatch):
    texts, answers = tmp_path / "press", tmp_path / "answers"
    monkeypatch.setattr(progress.press_releases, "DIR", texts)
    monkeypatch.setattr(progress, "ANSWERS", answers)
    monkeypatch.setattr(progress, "running", lambda lock: lock == "press.lock")
    for i in range(4):                                       # 100 texts every 100 seconds = 3600 per hour
        write(texts, f"2011_{i:03d}.parquet", 100, 1e9 + 100 * i)
    load, years, read = progress.steps({2011: 500, 2012: 300})
    assert (load.done, load.total, load.running) == (400, 800, True)
    assert round(load.per_hour) == 3600 and abs(load.hours_left - 1 / 9) < 1e-6
    assert years.set_index("year")["done"].to_dict() == {2011: 400, 2012: 0}
    assert [s.done for s in read] == [0, 0] and not read[0].running


def test_a_break_does_not_count_as_slow():
    f = pd.DataFrame({"n": [100] * 4, "at": [0, 100, 50_000, 50_100]})
    assert progress.speed(f, 1.0) == 3600
    assert progress.speed(f.head(1), 1.0) == 1.0


def test_durations_in_words():
    assert [progress.duration(h) for h in (0.001, 0.5, 1, 9.2, 76)] == ["1 Minute", "30 Minuten", "1 Stunde", "9 Stunden", "3,2 Tage"]
