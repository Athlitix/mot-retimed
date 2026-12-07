#!/usr/bin/env python
"""CMC affines (ARC-SORT sparse-LK similarity, third_party/arcsort/cmc.py) for splits that have
no cache yet (DanceTrack-train, SportsMOT-train), read straight from the zips.
Output: data/derived/cmc/<dataset>_<split>/<seq>.npy = {frame: 2x3 prev->curr affine}."""
from __future__ import annotations

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "arcsort"))
from cmc import CameraMotionCompensator  # noqa: E402

from permahorizon.census.gt_io import list_sequences, read_frame  # noqa: E402
from permahorizon.utils.runtime import atomic_write  # noqa: E402


def one(args):
    seq, out = args
    path = out / f"{seq.name}.npy"
    if path.exists():
        return seq.name, "skip"
    cmc = CameraMotionCompensator()
    aff = {f: cmc.apply(read_frame(seq, f, rgb=False)) for f in range(1, seq.length + 1)}
    with atomic_write(path) as fh:
        np.save(fh, aff, allow_pickle=True)
    return seq.name, "ok"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = ROOT / "data" / "derived" / "cmc" / f"{a.dataset}_{a.split}"
    out.mkdir(parents=True, exist_ok=True)
    seqs = list_sequences(a.dataset, a.split)
    with Pool(a.workers) as p:
        for name, st in p.imap_unordered(one, [(s, out) for s in seqs]):
            print(name, st, flush=True)


if __name__ == "__main__":
    main()
