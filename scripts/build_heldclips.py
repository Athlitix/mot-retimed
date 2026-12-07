#!/usr/bin/env python
"""Fixed held-out clips for the student health monitor (Advisor prereg review, rec. 1): 128 clips of
16 frames at stride 4 from DanceTrack-val and SportsMOT-val (never trained on), centre square crop
(full height) resized to 160 px, plus one fixed tube mask per clip. Loss only; never a read-out."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from permahorizon.census.gt_io import list_sequences, read_frame
from permahorizon.recipes.masks.vendor.videomae_masking_generator import TubeMaskingGenerator

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=128)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
rng = np.random.default_rng(a.seed)
seqs = list_sequences("dancetrack", "val") + list_sequences("sportsmot", "val")
clips, masks = [], []
gen = TubeMaskingGenerator((8, 10, 10), 0.9)
for k in range(a.n):
    s = seqs[k % len(seqs)]
    st = int(rng.integers(1, s.length - 60))
    fr = []
    for f in range(st, st + 64, 4):
        im = read_frame(s, f)
        h, w = im.shape[:2]
        x0 = (w - h) // 2
        fr.append(cv2.resize(im[:, x0:x0 + h], (160, 160), interpolation=cv2.INTER_AREA))
    clips.append(np.stack(fr))
    np.random.seed(int(rng.integers(2**31)))
    masks.append(gen().astype(bool))
out = ROOT / "data" / "derived" / "memmap"
np.save(out / "held_clips.npy", np.stack(clips))
np.save(out / "held_masks.npy", np.stack(masks))
print(np.stack(clips).shape)
