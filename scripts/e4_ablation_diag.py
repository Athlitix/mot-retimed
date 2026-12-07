#!/usr/bin/env python
"""Amendment 1, item 7 (Advisor G1 review R5): dev-only diagnostics of the A-ablated baseline.

Conditions, each scored on the post tube (the pre-registered score of the model):
  abl          hide post ∪ pre (the frozen A-ablated condition)
  abl_btube    + B's own box in the post samples (B's real position, from GT)
  abl_gap      + the linear interpolation of A's box from b− (last pre sample) to b+ (first post sample)
               over the hidden-gap samples, dilated by one token
  abl_both     both
Decision rule (fixed in the amendment): gap masking is adopted only if, for BOTH models on BOTH windows,
the frozen ablated accuracy CI on occ excludes 50% and abl_gap brings it inside. abl_btube is reported only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from permahorizon.census.gt_io import list_sequences, read_gt
from permahorizon.readout.composite import token_mask, worlds
from permahorizon.readout.packs import load_pack
from permahorizon.readout.windows import WINDOWS, select

ROOT = Path(__file__).resolve().parents[1]


def key(eid):
    return hashlib.sha1(eid.encode()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--window", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from run_readout import make_model
    model = make_model(a.model, "cuda")
    win = WINDOWS[a.window]
    ro = pd.read_parquet(ROOT / "data" / "derived" / "episodes" / "readout_set.parquet")
    dev = ro[ro.role == "dev"]
    seqs = {(s.dataset, s.split, s.name): s for ds in ("dancetrack", "sportsmot") for sp in ("val", "train")
            for s in list_sequences(ds, sp)}
    gts = {}
    rows = []
    tub = getattr(model, "tubelet", 2)
    for e in dev.itertuples():
        pk = load_pack(ROOT / "data" / "derived" / "packs" / win.grid / f"{key(e.episode_id)}.npz")
        idx = select(win, pk["js"])
        wa, wb, info = worlds(pk, idx)
        post = token_mask(info["box"], info["post"], 256, model.grid, tub)
        pre = token_mask(info["box"], info["pre"], 256, model.grid, tub) & ~post
        if post.sum() == 0 or info["pre"].sum() == 0:
            continue
        sk = (e.dataset, e.split, e.seq)
        if sk not in gts:
            g = read_gt(seqs[sk])
            gts[sk] = {(int(r[0]), int(r[1])): r[2:6].astype(float) for r in g}
        boxes = gts[sk]
        m = pk["meta"]
        fidx, js = pk["fidx"][idx], pk["js"][idx]
        # B's own boxes at the post samples (256-crop space)
        bb = np.full((len(idx), 4), np.nan)
        for i, (f, j) in enumerate(zip(fidx, js)):
            if j >= 0 and (int(f), int(e.cand_B)) in boxes:
                x, y, w, h = boxes[(int(f), int(e.cand_B))] * 0.5
                bb[i] = [(x - m["x0"]) * m["scale"], y * m["scale"], w * m["scale"], h * m["scale"]]
        btube = token_mask(bb, ~np.isnan(bb[:, 0]), 256, model.grid, tub)
        # gap: interpolate A's box between the last pre sample and the first post sample
        box = info["box"]
        pre_i = np.where(info["pre"])[0]
        post_i = np.where(info["post"])[0]
        gb = np.full_like(box, np.nan)
        if len(pre_i) and len(post_i):
            i0, i1 = pre_i.max(), post_i.min()
            for i in range(i0 + 1, i1):
                f = (i - i0) / (i1 - i0)
                gb[i] = (1 - f) * box[i0] + f * box[i1]
        gap = token_mask(gb, ~np.isnan(gb[:, 0]), 256, model.grid, tub, dilate=1)
        xa, xb = model.prep(wa), model.prep(wb)
        base = (post | pre).reshape(-1)
        sc = post.reshape(-1)
        r = {"episode_id": e.episode_id, "cls": e.cls, "bin": e.bin, "dt": win and pk["meta"]["dt"]}
        for name, extra in (("abl", None), ("abl_btube", btube), ("abl_gap", gap), ("abl_both", btube | gap)):
            hide = base if extra is None else base | extra.reshape(-1)
            r[f"s_{name}"] = model.s_on(xa, xb, hide, sc & hide)
        rows.append(r)
    d = pd.DataFrame(rows)
    out = ROOT / "results" / "E4" / "ablation_diag"
    out.mkdir(parents=True, exist_ok=True)
    d.to_parquet(out / f"{a.model}_{a.window}.parquet")
    summ = {}
    for cls, g in [("all", d)] + list(d.groupby("cls")):
        n = len(g)
        summ[cls] = {"n": n}
        for c in ("abl", "abl_btube", "abl_gap", "abl_both"):
            p = float((g[f"s_{c}"] > 0).mean())
            se = np.sqrt(p * (1 - p) / max(n, 1))
            summ[cls][c] = [p, p - 1.96 * se, p + 1.96 * se]
    (out / f"{a.model}_{a.window}.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
