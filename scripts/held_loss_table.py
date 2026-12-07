#!/usr/bin/env python
"""Held-loss table (Amendment 4 item 5d; Day-14 review R1(d); descriptive, never a criterion): norm-pix loss of
the 128 fixed held clips at 160 and 224 px for the step-0 ViT-S and every arm's 100 % checkpoint.

The 224-px clips replay build_heldclips.py's RNG stream (same sequences, start frames and mask seeds) and crop at
224 px from the source frames; the replay at 160 px is checked against the stored held_clips.npy first. Masks at
224 px are fresh tube masks (8x14x14, ratio 0.9) drawn with the same per-clip seeds."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from permahorizon.census.gt_io import list_sequences, read_frame
from permahorizon.intervention.student import load_student
from permahorizon.recipes.masks.vendor.videomae_masking_generator import TubeMaskingGenerator

ROOT = Path(__file__).resolve().parents[1]
MEM = ROOT / "data" / "derived" / "memmap"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
NOTE = ("descriptive (A4 item 5d); 128 held clips, norm-pix loss, fixed masks. step-0 was pre-trained at 224 px and "
        "never trained at 160 px; arms were trained at 160 px; no row compares a model with step-0 at a shared training "
        "resolution; the 2026-10-19 health rule applies at 160 px only and does not fire.")
ARMS = [f"{a}-s{s}" for a in ("pi_star", "pi_ctrl", "pi_a") for s in (0, 1, 2)]


def replay(size: int, n: int = 128, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    seqs = list_sequences("dancetrack", "val") + list_sequences("sportsmot", "val")
    gen = TubeMaskingGenerator((8, size // 16, size // 16), 0.9)
    clips, masks = [], []
    for k in range(n):
        s = seqs[k % len(seqs)]
        st = int(rng.integers(1, s.length - 60))
        fr = []
        for f in range(st, st + 64, 4):
            im = read_frame(s, f)
            h, w = im.shape[:2]
            x0 = (w - h) // 2
            fr.append(cv2.resize(im[:, x0:x0 + h], (size, size), interpolation=cv2.INTER_AREA))
        clips.append(np.stack(fr))
        np.random.seed(int(rng.integers(2**31)))
        masks.append(gen().astype(bool))
    return np.stack(clips), np.stack(masks)


def held(size: int):
    if size == 160:
        c, m = np.load(MEM / "held_clips.npy"), np.load(MEM / "held_masks.npy")
    else:
        p = MEM / "held_clips_224.npz"
        if not p.exists():
            c160, _ = replay(160, n=4)
            assert np.array_equal(c160, np.load(MEM / "held_clips.npy", mmap_mode="r")[:4]), "replay mismatch"
            c, m = replay(224)
            np.savez(p, clips=c, masks=m)
        z = np.load(p)
        c, m = z["clips"], z["masks"]
    x = torch.from_numpy(c).permute(0, 1, 4, 2, 3).float().div(255)
    return (x - MEAN[None]) / STD[None], torch.from_numpy(m)


@torch.no_grad()
def loss(model, data) -> float:
    model.eval().cuda()
    ls = []
    for i in range(0, len(data[0]), 16):
        with torch.autocast("cuda", dtype=torch.float16):
            ls.append(model(pixel_values=data[0][i:i + 16].cuda(), bool_masked_pos=data[1][i:i + 16].cuda()).loss.item())
    model.cpu()
    return float(np.mean(ls))


ap = argparse.ArgumentParser()
ap.add_argument("--init", default="checkpoints/student/vits_k400_1600.pth")
ap.add_argument("--out", default="docs/results/E9/held_loss.json")
a = ap.parse_args()
rows = []
for size in (160, 224):
    data = held(size)
    for name in ["step0"] + ARMS:
        m = load_student(a.init, size, 16)
        if name != "step0":
            w = ROOT / "checkpoints" / "intervention" / "full" / name / "weights_step40000.pt"
            sd = {k: v.float() for k, v in torch.load(w, map_location="cpu").items()}
            missing, unexpected = m.load_state_dict(sd, strict=False)
            assert not unexpected and all("position_embeddings" in k for k in missing)
        rows.append({"model": name, "size": size, "held_loss": loss(m, data)})
        print(rows[-1], flush=True)
out = ROOT / a.out
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({"note": NOTE, "rows": rows}, indent=1))
print("wrote", out)
