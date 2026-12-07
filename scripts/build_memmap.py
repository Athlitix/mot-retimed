#!/usr/bin/env python
"""Intervention frames: every frame of the *pool* train sequences (DanceTrack-train-pool +
SportsMOT-train-pool), resized to 180 x 320 (short side 180; both datasets are 16:9), uint8 memmap
data/derived/memmap/frames.u8 (N, 180, 320, 3) + index.parquet (seq, frame, row, ts, fps, dataset).
Never contains a read-out (val / held) sequence."""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from permahorizon.census.gt_io import frame_bytes, list_sequences
from permahorizon.utils.provenance import write_provenance

ROOT = Path(__file__).resolve().parents[1]
H, W = 180, 320


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "derived" / "memmap"))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    man = json.loads((ROOT / "data" / "derived" / "episodes" / "split_manifest.json").read_text())
    pool = {k for k, v in man["partition"].items() if v == "pool"}
    seqs = [s for ds in ("dancetrack", "sportsmot") for s in list_sequences(ds, "train")
            if f"{ds}/{s.name}" in pool]
    n = sum(s.length for s in seqs)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    mm = np.lib.format.open_memmap(out / "frames.npy", mode="w+", dtype=np.uint8, shape=(n, H, W, 3))
    rows, r0 = [], 0
    for s in seqs:
        tb = pd.read_parquet(ROOT / "data" / "derived" / "timebase" / f"{s.dataset}_train.parquet")
        ts = tb[tb.seq == s.name].sort_values("frame").ts.values

        def load(f, s=s):
            im = cv2.imdecode(np.frombuffer(frame_bytes(s, f), np.uint8), cv2.IMREAD_REDUCED_COLOR_2)
            return cv2.cvtColor(cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)

        with ThreadPoolExecutor(a.workers) as ex:
            for i, im in enumerate(ex.map(load, range(1, s.length + 1))):
                mm[r0 + i] = im
        rows += [{"dataset": s.dataset, "seq": s.name, "frame": f, "row": r0 + f - 1, "ts": float(ts[f - 1]),
                  "fps": s.fps} for f in range(1, s.length + 1)]
        r0 += s.length
        print(s.name, r0, "/", n, flush=True)
    mm.flush()
    pd.DataFrame(rows).to_parquet(out / "index.parquet")
    write_provenance(out, vars(a) | {"n_frames": n, "n_seqs": len(seqs)})


if __name__ == "__main__":
    main()
