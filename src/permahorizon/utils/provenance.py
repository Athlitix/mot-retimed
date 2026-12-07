"""Write resolved config + git state next to every output (CLAUDE.md: deterministic, traceable)."""
from __future__ import annotations

import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def git_state() -> dict:
    def g(*a):
        try:
            return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True,
                                  check=True).stdout.strip()
        except Exception:
            return ""
    return {"commit": g("rev-parse", "HEAD"), "branch": g("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(g("status", "--porcelain", "--untracked-files=no", "--", ".",
                            ":!experiments/*.jsonl", ":!docs/EXPERIMENT_LOG.md", ":!**/provenance*.json"))}


def write_provenance(out_dir: str | Path, config: dict, name: str = "provenance.json") -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rec = {"time": dt.datetime.now(dt.timezone.utc).isoformat(), "argv": sys.argv,
           "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in config.items()},
           **git_state()}
    (out / name).write_text(json.dumps(rec, indent=1, default=str))
