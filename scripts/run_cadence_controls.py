#!/usr/bin/env python
"""E2 controls for the 5-frame cadence (Advisor day-1 condition; METRICS §6).

1. Codec negative control (GOP proxy). The frames ship as JPEGs, so the source GOP is not
   observable. A codec cadence (I/P/B quality cycling) modulates per-frame *sharpness*; a dropped
   source frame modulates only the frame-to-frame *motion*. We compute the per-frame
   high-frequency energy (Laplacian variance at 1/4 res) and its lag-5 ACF excess next to the
   frame-difference lag-5 excess. Drop cadence: diff excess high, sharpness excess ~0.
2. CoTracker3 dense tracks (offline model, 3060) on the three named SportsMOT clips: pooled
   acceleration lag-5 excess of pixel tracks on the nominal vs re-timed time base, compared with
   the GT boxes. Pixel tracks that lose the cadence after re-timing while GT keeps it mark an
   annotation residue."""
from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from permahorizon.census.gt_io import frame_bytes, list_sequences, read_frame, read_gt
from permahorizon.hygiene import cadence as C
from permahorizon.utils.provenance import write_provenance

ROOT = Path(__file__).resolve().parents[1]
NAMED = ["v_ITo3sCnpw_k_c012", "v_i2_L4qquVg0_c007", "v_0kUtTtmLaJA_c004"]


def sharpness(seq) -> np.ndarray:
    out = []
    for f in range(1, seq.length + 1):
        im = cv2.imdecode(np.frombuffer(frame_bytes(seq, f), np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_4)
        out.append(cv2.Laplacian(im, cv2.CV_32F).var())
    return np.array(out)


def one_sharp(seq):
    d = np.load(ROOT / "data" / "derived" / "framediff" / f"{seq.dataset}_{seq.split}" / f"{seq.name}.npy")
    s = sharpness(seq)
    a_d, a_s = C.acf(C.highpass(d)), C.acf(C.highpass(s))
    return {"dataset": seq.dataset, "split": seq.split, "seq": seq.name,
            "diff_lag5_excess": C.lag5_excess(a_d), "sharp_lag5_excess": C.lag5_excess(a_s),
            "diff_detected": C.detect(d)["detected"]}


def cotracker(seq, ts: np.ndarray, n_frames: int, grid: int, device: str, chunk: int = 50) -> dict:
    import torch
    model = torch.hub.load("facebookresearch/co-tracker", "cotracker3_offline").to(device).eval()
    frames = np.stack([cv2.resize(read_frame(seq, f), (448, 256)) for f in range(1, n_frames + 1)])
    chunks = []  # independent 50-frame chunks (fits 6 GB); the ACF only needs lags <= 10
    for s0 in range(0, n_frames - chunk + 1, chunk):
        video = torch.from_numpy(frames[s0:s0 + chunk]).permute(0, 3, 1, 2)[None].float().to(device)
        with torch.no_grad(), torch.autocast(device, dtype=torch.float16):
            tracks, vis = model(video, grid_size=grid)
        chunks.append((s0, tracks[0].float().cpu().numpy(), vis[0].cpu().numpy() > 0.5))
        del video, tracks, vis
        torch.cuda.empty_cache()
    res = {}
    for name, tfull in (("nominal", np.arange(n_frames) / seq.fps), ("retimed", ts[:n_frames])):
        acc = []
        for s0, tr, vi in chunks:
          t = tfull[s0:s0 + chunk]
          for j in range(tr.shape[1]):
            if vi[:, j].mean() < 0.95:
                continue
            for c in (tr[:, j, 0], tr[:, j, 1]):
                h1, h2 = t[1:-1] - t[:-2], t[2:] - t[1:-1]
                acc.append(2 * ((c[2:] - c[1:-1]) / h2 - (c[1:-1] - c[:-2]) / h1) / (h1 + h2))
        a = C.pooled_acf(acc)
        res[name] = {"acf": a, "lag5_excess": C.lag5_excess(a), "n_tracks": len(acc) // 2}
    gt = read_gt(seq)
    gt = gt[gt[:, 0] <= n_frames]
    for name, t in (("gt_nominal", np.arange(seq.length) / seq.fps), ("gt_retimed", ts)):
        a, _ = C.gt_accel(gt, t)
        res[name] = {"lag5_excess": C.lag5_excess(C.pooled_acf(a))}
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["sharp", "cotracker", "all"], default="all")
    ap.add_argument("--frames", type=int, default=250)
    ap.add_argument("--grid", type=int, default=30)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = ROOT / "results" / "E2"
    out.mkdir(parents=True, exist_ok=True)
    if a.part in ("sharp", "all"):
        seqs = [s for ds, sp in (("sportsmot", "val"), ("sportsmot", "train"), ("dancetrack", "val"),
                                 ("dancetrack", "train"), ("mot17", "train")) for s in list_sequences(ds, sp)]
        with Pool(a.workers) as p:
            rows = p.map(one_sharp, seqs)
        pd.DataFrame(rows).to_csv(out / "codec_control.csv", index=False)
        print(pd.DataFrame(rows).groupby(["dataset", "diff_detected"])[["diff_lag5_excess", "sharp_lag5_excess"]].median())
    if a.part in ("cotracker", "all"):
        tb = pd.read_parquet(ROOT / "data" / "derived" / "timebase" / "sportsmot_val.parquet")
        seqs = {s.name: s for s in list_sequences("sportsmot", "val")}
        res = {}
        for name in NAMED:
            ts = tb[tb.seq == name].sort_values("frame").ts.values
            res[name] = cotracker(seqs[name], ts, a.frames, a.grid, "cuda")
            print(name, json.dumps({k: round(v["lag5_excess"], 3) for k, v in res[name].items()}), flush=True)
        (out / "cotracker3_named.json").write_text(json.dumps(res, indent=1))
    write_provenance(out, vars(a), name=f"provenance_controls_{a.part}.json")


if __name__ == "__main__":
    main()
