#!/usr/bin/env python
"""Experiment run tracker.

Every run (local or cloud, ok/failed/cancelled/smoke) is recorded here:
  - experiments/registry.jsonl : one JSON event per line (start / attempt / finish)
  - docs/EXPERIMENT_LOG.md     : one human-readable row per finished run

Usage:
  RUN=$(python scripts/track.py start --exp E1 --name census --machine laptop --config cfg.yaml)
  python scripts/track.py attempt $RUN --note "resumed after OOM"
  python scripts/track.py finish $RUN --status ok --outputs data/derived/x --result "..." --gpu-h 0.5
  python scripts/track.py list [--exp E1] [--status running]
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "experiments" / "registry.jsonl"
LOG_MD = ROOT / "docs" / "EXPERIMENT_LOG.md"
STATUSES = ("ok", "failed", "cancelled", "smoke")


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except subprocess.CalledProcessError:
        return ""


def git_state() -> dict:
    return {
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD") or "(none)",
        "commit": _git("rev-parse", "--short", "HEAD") or "(none)",
        "dirty": bool(_git("status", "--porcelain", "--untracked-files=no", "--", ".",
                           ":!experiments/*.jsonl", ":!docs/EXPERIMENT_LOG.md")),
    }


def config_hash(path: str | None) -> str | None:
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        sys.exit(f"track.py: config not found: {path}")
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12]


def append_event(event: dict) -> None:
    REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    with REGISTRY.open("a") as f:
        f.write(json.dumps(event, sort_keys=True) + "\n")


def load_runs() -> dict[str, dict]:
    """Fold the event stream into one state dict per run id."""
    runs: dict[str, dict] = {}
    if not REGISTRY.exists():
        return runs
    for line in REGISTRY.read_text().splitlines():
        if not line.strip():
            continue
        ev = json.loads(line)
        run = runs.setdefault(ev["run_id"], {"attempts": 0})
        if ev["event"] == "start":
            run.update(ev, attempts=1, status="running")
        elif ev["event"] == "attempt":
            run["attempts"] += 1
            run["status"] = "running"
        elif ev["event"] == "finish":
            run.update({k: v for k, v in ev.items() if k not in ("event", "time")},
                       finished=ev["time"])
    return runs


def cmd_start(a: argparse.Namespace) -> None:
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_id = f"{a.exp}-{stamp}-{a.name}"
    state = git_state()
    if state["dirty"]:
        print(f"track.py: WARNING working tree is dirty; run {run_id} flagged", file=sys.stderr)
    append_event({"event": "start", "time": _now(), "run_id": run_id, "exp": a.exp,
                  "name": a.name, "machine": a.machine, "config": a.config,
                  "config_hash": config_hash(a.config), "note": a.note, **state})
    print(run_id)


def cmd_attempt(a: argparse.Namespace) -> None:
    if a.run_id not in load_runs():
        sys.exit(f"track.py: unknown run {a.run_id}")
    append_event({"event": "attempt", "time": _now(), "run_id": a.run_id, "note": a.note,
                  **git_state()})


def cmd_finish(a: argparse.Namespace) -> None:
    runs = load_runs()
    if a.run_id not in runs:
        sys.exit(f"track.py: unknown run {a.run_id}")
    run = runs[a.run_id]
    append_event({"event": "finish", "time": _now(), "run_id": a.run_id, "status": a.status,
                  "outputs": a.outputs, "result": a.result, "gpu_h": a.gpu_h,
                  "cost_usd": a.cost_usd, "note": a.note})
    row = " | ".join([
        run["time"][:10], run["exp"], f"`{a.run_id}`",
        f"`{run['commit']}`{' (dirty)' if run['dirty'] else ''} on `{run['branch']}`",
        f"`{run['config']}`" if run.get("config") else "—", run["machine"],
        f"`{a.outputs}`" if a.outputs else "—",
        f"**{a.status}** {a.result or ''}".strip(),
        "; ".join(x for x in [f"{a.gpu_h} GPU-h" if a.gpu_h else "",
                              f"${a.cost_usd}" if a.cost_usd else "",
                              f"{run['attempts']} attempts" if run["attempts"] > 1 else "",
                              a.note or ""] if x) or "—",
    ])
    with LOG_MD.open("a") as f:
        f.write(f"| {row} |\n")


def cmd_list(a: argparse.Namespace) -> None:
    for rid, r in load_runs().items():
        if a.exp and r.get("exp") != a.exp:
            continue
        if a.status and r.get("status") != a.status:
            continue
        print(f"{rid:55s} {r.get('status', '?'):10s} {r.get('machine', ''):8s} "
              f"{r.get('commit', '')} {r.get('result') or ''}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start")
    s.add_argument("--exp", required=True)
    s.add_argument("--name", required=True)
    s.add_argument("--machine", required=True, choices=["laptop", "kaggle", "runpod", "other"])
    s.add_argument("--config")
    s.add_argument("--note")
    s.set_defaults(fn=cmd_start)
    t = sub.add_parser("attempt")
    t.add_argument("run_id")
    t.add_argument("--note")
    t.set_defaults(fn=cmd_attempt)
    f = sub.add_parser("finish")
    f.add_argument("run_id")
    f.add_argument("--status", required=True, choices=STATUSES)
    f.add_argument("--outputs")
    f.add_argument("--result")
    f.add_argument("--gpu-h", type=float)
    f.add_argument("--cost-usd", type=float)
    f.add_argument("--note")
    f.set_defaults(fn=cmd_finish)
    ls = sub.add_parser("list")
    ls.add_argument("--exp")
    ls.add_argument("--status")
    ls.set_defaults(fn=cmd_list)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
