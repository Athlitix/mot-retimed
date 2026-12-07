#!/usr/bin/env python
"""E2 time-base hygiene (Section 2 / C5): pixel frame-difference cadence per sequence, drop-phase
detection, re-timed timestamps, and GT validation (lag-5 acceleration ACF excess, stride power).

Outputs: data/derived/timebase/<dataset>_<split>.parquet (seq, frame [1-based], ts [s]) and
         results/E2/<dataset>_<split>.json (per-sequence report)."""
from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from permahorizon.census.gt_io import frame_bytes, list_sequences, read_gt
from permahorizon.hygiene import cadence as C
from permahorizon.utils.provenance import write_provenance

ROOT = Path(__file__).resolve().parents[1]


def framediff(seq) -> np.ndarray:
    prev, d = None, []
    for f in range(1, seq.length + 1):
        im = cv2.imdecode(np.frombuffer(frame_bytes(seq, f), np.uint8),
                          cv2.IMREAD_REDUCED_GRAYSCALE_8).astype(np.float32)
        if prev is not None:
            d.append(np.abs(im - prev).mean())
        prev = im
    return np.array(d)


def sharpness(seq) -> np.ndarray:
    out = []
    for f in range(1, seq.length + 1):
        im = cv2.imdecode(np.frombuffer(frame_bytes(seq, f), np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_4)
        out.append(cv2.Laplacian(im, cv2.CV_32F).var())
    return np.array(out)


def cached(kind: str, seq, fn) -> np.ndarray:
    path = ROOT / "data" / "derived" / kind / f"{seq.dataset}_{seq.split}" / f"{seq.name}.npy"
    if path.exists():
        return np.load(path)
    x = fn(seq)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, x)
    return x


LAGS = tuple(range(1, 8))


def one(seq):
    d = cached("framediff", seq, framediff)
    sh = cached("sharpness", seq, sharpness)
    det = C.detect_period(d)
    P = det["period"]
    a_sh = C.acf(C.highpass(sh), LAGS)
    # MOT17 is reported but never re-timed (excluded from dynamics; GT keyframe cadence)
    retime = det["detected"] and seq.dataset != "mot17"
    ts = C.timestamps_period(seq.length, seq.fps, P, det["phases"], retime)
    gt = read_gt(seq)
    a_u, v_u = C.gt_accel(gt, np.arange(seq.length) / seq.fps)
    acf_u = C.pooled_acf(a_u, LAGS)
    rep = {"seq": seq.name, "fps": seq.fps, "n": seq.length, "period": P,
           "detected": det["detected"], "retimed": retime,
           "src_fps": seq.fps * (P + 1) / P if retime else seq.fps,
           "pix_excess": det["excess"], "pix_acf": det["acf"], "phase_changes": det["phase_changes"],
           "sharp_excess_P": C.lag_excess(a_sh, P),
           "gt_acf_uniform": acf_u, "gt_excess_P_uniform": C.lag_excess(acf_u, P),
           "gt_lag5_excess_uniform": C.lag5_excess(acf_u),
           "band_uniform": C.band_power(v_u, seq.fps),
           "n_acc": int(sum(len(a) for a in a_u)), "linear_triplets": C.linear_triplet_fraction(gt)}
    if retime:
        a_r, v_r = C.gt_accel(gt, ts)
        acf_r = C.pooled_acf(a_r, LAGS)
        rep["gt_acf_retimed"] = acf_r
        rep["gt_excess_P_retimed"] = C.lag_excess(acf_r, P)
        rep["band_retimed"] = C.band_power(v_r, rep["src_fps"], resample=True)
        a_n = [np.convolve(a, np.ones(P) / P, mode="same") for a in a_u]
        rep["gt_excess_P_notch"] = C.lag_excess(C.pooled_acf(a_n, LAGS), P)
    return rep, pd.DataFrame({"seq": seq.name, "frame": np.arange(1, seq.length + 1), "ts": ts})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="sportsmot:val,sportsmot:train,dancetrack:val,dancetrack:train,mot17:train")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out_tb = ROOT / "data" / "derived" / "timebase"
    out_rep = ROOT / "results" / "E2"
    out_tb.mkdir(parents=True, exist_ok=True)
    out_rep.mkdir(parents=True, exist_ok=True)
    for item in a.sets.split(","):
        ds, sp = item.split(":")
        seqs = list_sequences(ds, sp)
        with Pool(a.workers) as p:
            res = p.map(one, seqs)
        reps = [r for r, _ in res]
        pd.concat([t for _, t in res]).to_parquet(out_tb / f"{ds}_{sp}.parquet")
        (out_rep / f"{ds}_{sp}.json").write_text(json.dumps(reps, indent=1))
        per = pd.Series([r["period"] for r in reps if r["detected"]]).value_counts().to_dict()
        print(f"{ds} {sp}: {len(reps)} seqs, drop cadence detected in {sum(per.values())} {per}", flush=True)
    write_provenance(out_rep, vars(a))


if __name__ == "__main__":
    main()
