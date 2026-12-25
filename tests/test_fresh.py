"""The dashboard takes over changed code without a restart."""
import importlib
import sys

from app import fresh


def test_changed_code_counts_without_a_restart(tmp_path, monkeypatch):
    one, deep = tmp_path / "fresh_one.py", tmp_path / "fresh_pkg" / "deep.py"
    deep.parent.mkdir()
    one.write_text("X = 1")
    deep.write_text("Y = 1")
    monkeypatch.syspath_prepend(tmp_path)
    names, known = ("fresh_one", "fresh_pkg"), {}

    def load():
        return importlib.import_module("fresh_one").X, importlib.import_module("fresh_pkg.deep").Y

    assert not fresh.renew(tmp_path, known, names) and load() == (1, 1)       # just started: nothing was loaded before
    assert not fresh.renew(tmp_path, known, names)                            # nothing has changed
    deep.write_text("Y = 22")
    assert load() == (1, 1)                                                   # without it the old code would stay
    ours = sys.modules["app.fresh"]
    assert fresh.renew(tmp_path, known, names) and load() == (1, 22)
    assert sys.modules["app.fresh"] is ours and not fresh.renew(tmp_path, known, names)
    assert fresh.renew(tmp_path, {}, names)                                   # loaded at some time nobody knows: again, to be safe
    for n in [n for n in sys.modules if n.split(".")[0] in names]:
        del sys.modules[n]
