#!/usr/bin/env python
"""Two-worlds identity read-out (METRICS §2) for one (model, window) over a set of episodes.
Rows: results/readout/<model>/<window>/<split>/rows.parquet (resumable in parts of 50 episodes).

  --model  dinov2-base | videomae-base-short | videomae-base | videomae-base-short-ssv2 |
           videomae-base-ssv2 | videomae-large | vjepa2-vitl[-blank|-leaky] | vjepa2-vith | vjepa2-vitg |
           path to a student checkpoint dir (VideoMAEForPreTraining)
  --split  dev | test | smoke (ids from --ids)
"""
from __future__ import annotations

import argparse
import hashlib
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from permahorizon.readout.composite import texture_std, token_mask, worlds
from permahorizon.readout.packs import load_pack
from permahorizon.readout.windows import WINDOWS, select
from permahorizon.utils.provenance import write_provenance

ROOT = Path(__file__).resolve().parents[1]


def key(eid: str) -> str:
    return hashlib.sha1(eid.encode()).hexdigest()[:16]


def prereg_tagged() -> bool:
    """True iff git tag prereg-v1 exists (on Kaggle, where there is no repo, the runner passes
    PH_PREREG_COMMIT, set by build_runner only when the tag exists)."""
    import subprocess
    if os.environ.get("PH_PREREG_COMMIT"):
        return True
    r = subprocess.run(["git", "rev-parse", "-q", "--verify", "refs/tags/prereg-v1"], cwd=ROOT,
                       capture_output=True, text=True)
    return r.returncode == 0


def make_model(name: str, device: str):
    mi = None
    if name.endswith(("-mi0", "-mi1")):  # predictor mask-token index variant (Amendment 1, item 6)
        name, mi = name[:-4], int(name[-1])
    m = _make_model(name, device)
    if mi is not None:
        (m.ad if hasattr(m, "ad") else m).mask_index = mi
    return m


def _make_model(name: str, device: str):
    if name.startswith("dinov2"):
        from permahorizon.readout.adapters.dinov2 import DINOv2Adapter
        return DINOv2Adapter(f"facebook/{name}", device)
    if name.startswith("videomae") or Path(name).exists():
        from permahorizon.readout.adapters.videomae import VideoMAEAdapter
        return VideoMAEAdapter(name if Path(name).exists() else f"MCG-NJU/{name}", device)
    if name == "vjepa-vitl16":
        from permahorizon.readout.adapters.vjepa1 import VJEPA1Scorer
        return VJEPA1Scorer(device=device)
    if name.startswith("vjepa2"):
        from permahorizon.readout.adapters.vjepa2 import VJEPA2Adapter, VJEPA2Scorer, VJEPA2Spec
        base, _, variant = name.partition("-")[2].partition("-")
        tw = "hf"
        if variant == "ema":  # targets from the EMA target encoder in original/model.pth (Amendment 2)
            tw, variant = "ema", ""
        ad = VJEPA2Adapter(VJEPA2Spec(hf_id=f"facebook/vjepa2-{base}-fpc64-256"), device, target_weights=tw)
        return VJEPA2Scorer(ad, variant or "drop")
    raise ValueError(name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--window", required=True, choices=list(WINDOWS))
    ap.add_argument("--split", required=True, choices=["dev", "test", "smoke"])
    ap.add_argument("--ids")
    ap.add_argument("--subset", help="file of episode ids to restrict to (e.g. high-h subset)")
    ap.add_argument("--packs", default=str(ROOT / "data" / "derived" / "packs"))
    ap.add_argument("--episodes", default=str(ROOT / "data" / "derived" / "episodes" / "readout_set.parquet"))
    ap.add_argument("--out", default=str(ROOT / "results" / "readout"))
    ap.add_argument("--tag", default="")
    ap.add_argument("--sctrl", action="store_true", help="also compute the S-ctrl conditions (Amendment 1)")
    ap.add_argument("--time-budget-h", type=float, default=float(os.environ.get("PH_TIME_BUDGET_H", 0) or 0))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    if a.split == "test" and not prereg_tagged():
        raise SystemExit("test read-outs are blocked until the prereg-v1 tag exists (CLAUDE.md)")
    ro = pd.read_parquet(a.episodes)
    if a.split == "smoke":
        ids = Path(a.ids).read_text().split()
        ro = ro[ro.episode_id.isin(ids)]
        assert len(ro) <= 20, "smoke runs are limited to 20 episodes"
    else:
        ro = ro[ro.role == a.split]
    if a.subset:
        ro = ro[ro.episode_id.isin(Path(a.subset).read_text().split())]
    win = WINDOWS[a.window]
    mname = Path(a.model).name if Path(a.model).exists() else a.model
    out = Path(a.out) / f"{mname}{a.tag}" / a.window / a.split
    out.mkdir(parents=True, exist_ok=True)
    done = set()
    for p in out.glob("part-*.parquet"):
        done |= set(pd.read_parquet(p, columns=["episode_id"]).episode_id)
    todo = [e for e in ro.itertuples() if e.episode_id not in done]
    print(f"{mname} {a.window} {a.split}: {len(todo)} to do, {len(done)} done", flush=True)
    model = make_model(a.model, "cuda")
    t0, rows, part = time.time(), [], len(list(out.glob("part-*.parquet")))
    deadline = t0 + a.time_budget_h * 3600 - 600 if a.time_budget_h else None
    prog = Path(os.environ.get("PH_OUT", out)) / "progress.json"
    for k, e in enumerate(todo):
        pack = load_pack(Path(a.packs) / win.grid / f"{key(e.episode_id)}.npz")
        idx = select(win, pack["js"])
        wa, wb, info = worlds(pack, idx)
        tub = getattr(model, "tubelet", 2)
        post_tok = token_mask(info["box"], info["post"], 256, model.grid, tub)
        pre_tok = token_mask(info["box"], info["pre"], 256, model.grid, tub)
        row = {"episode_id": e.episode_id, "model": mname, "window": a.window,
               "n_post": int(info["post"].sum()), "n_pre": int(info["pre"].sum()),
               "n_post_tok": int(post_tok.sum()), "n_pre_tok": int((pre_tok & ~post_tok).sum()),
               "dt": pack["meta"]["dt"], "tex_a": texture_std(pack["a_crop"][idx], info["post"]),
               "tex_b": texture_std(pack["b_crop"][idx], info["post"])}
        if row["n_post_tok"] == 0:
            row["skip"] = "no post tube in window"
        else:
            row.update(model.score(wa, wb, post_tok, pre_tok))
            if a.sctrl:
                from permahorizon.readout.sctrl import sctrl
                row.update(sctrl(model, wa, wb, post_tok, pre_tok))
        rows.append(row)
        if len(rows) == 50 or k == len(todo) - 1:
            pd.DataFrame(rows).to_parquet(out / f"part-{part:04d}.parquet")
            part, rows = part + 1, []
            rate = (k + 1) / (time.time() - t0)
            prog.write_text(f'{{"done": {k + 1 + len(done)}, "total": {len(ro)}, "eps_per_s": {rate:.3f}}}')
            print(f"{k + 1}/{len(todo)} {rate:.2f} ep/s", flush=True)
            if deadline and time.time() > deadline:
                print("time budget reached; stopping cleanly (resume to continue)")
                break
    write_provenance(out, vars(a))


if __name__ == "__main__":
    main()
