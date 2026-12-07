import importlib.util
import json
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "track", Path(__file__).resolve().parents[1] / "scripts" / "track.py")


def load(tmp_path, monkeypatch):
    track = importlib.util.module_from_spec(SPEC)
    SPEC.loader.exec_module(track)
    monkeypatch.setattr(track, "REGISTRY", tmp_path / "registry.jsonl")
    monkeypatch.setattr(track, "LOG_MD", tmp_path / "LOG.md")
    return track


def test_start_attempt_finish_roundtrip(tmp_path, monkeypatch, capsys):
    track = load(tmp_path, monkeypatch)
    ns = type("NS", (), {})
    a = ns(); a.exp, a.name, a.machine, a.config, a.note = "E1", "census", "laptop", None, None
    track.cmd_start(a)
    rid = capsys.readouterr().out.strip()
    assert rid.startswith("E1-") and rid.endswith("-census")
    b = ns(); b.run_id, b.note = rid, "resume"
    track.cmd_attempt(b)
    c = ns()
    c.run_id, c.status, c.outputs, c.result, c.gpu_h, c.cost_usd, c.note = (
        rid, "ok", "out/", "42 episodes", 0.5, None, None)
    track.cmd_finish(c)
    runs = track.load_runs()
    assert runs[rid]["status"] == "ok" and runs[rid]["attempts"] == 2
    events = [json.loads(x)["event"] for x in (tmp_path / "registry.jsonl").read_text().splitlines()]
    assert events == ["start", "attempt", "finish"]
    assert "42 episodes" in (tmp_path / "LOG.md").read_text()
