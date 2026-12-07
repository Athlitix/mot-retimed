import pytest

from permahorizon.utils.runtime import TimeBudget, atomic_write, pending_units


def test_atomic_write_commits_on_success(tmp_path):
    p = tmp_path / "a" / "out.txt"
    with atomic_write(p, "w") as f:
        f.write("ok")
    assert p.read_text() == "ok"
    assert not list(p.parent.glob(".*.tmp"))


def test_atomic_write_leaves_nothing_on_crash(tmp_path):
    p = tmp_path / "out.txt"
    with pytest.raises(RuntimeError):
        with atomic_write(p, "w") as f:
            f.write("partial")
            raise RuntimeError
    assert not p.exists()
    assert not list(tmp_path.glob(".*.tmp"))


def test_pending_units_skips_done(tmp_path):
    (tmp_path / "seq1.parquet").write_text("x")
    assert pending_units(["seq1", "seq2"], tmp_path, ".parquet") == ["seq2"]


def test_time_budget():
    assert not TimeBudget(None).expired()
    assert TimeBudget(0.0, margin_min=0).expired()
    assert TimeBudget(1.0).remaining_s() > 0
