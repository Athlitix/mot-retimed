#!/usr/bin/env python
"""E14 (prereg/PLAN_E14_2026-10-21.md): run off-the-shelf trackers on the nominal, re-timed and placebo clocks.

Run with ARC-SORT's environment (tracker libraries, TrackEval):
    ARC=../../ARC-SORT; PYTHONPATH=$ARC $ARC/arcsort-env/bin/python scripts/e14_tracker_retime.py \
        --dataset sportsmot --cond retimed --trackers sort,bytetrack,ocsort,botsort,arcsort

Re-timing is tracker-agnostic: before real frame f the tracker gets k_f virtual steps (no detections, previous real
frame image, identity CMC for ARC-SORT) whose outputs are discarded, so one tracker step = one source frame.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ARC = (ROOT / ".." / ".." / "ARC-SORT").resolve()
sys.path.insert(0, str(ARC))
import tools.compare_trackers as ct  # noqa: E402
from tools.run_cached import load_detections  # noqa: E402

DS = {
    "sportsmot": {"data": ARC / "data/SportsMOT/val", "det": ARC / "detections/sportsmot_val_yolox_x",
                  "config": ARC / "configs/arcsort_sportsmot.yaml", "emb": ARC / "emb_cache/sportsmot_val_osnet",
                  "cmc": ARC / "cmc_cache/sportsmot_val", "fps": 25.0, "tb": "sportsmot_val"},
    "dancetrack": {"data": ARC / "data/DanceTrack/val", "det": ARC / "detections/dancetrack_val_yolox_x_norm",
                   "config": ARC / "configs/arcsort_full.yaml", "emb": ARC / "emb_cache/dancetrack_val",
                   "cmc": ARC / "cmc_cache/dancetrack_val", "fps": 20.0, "tb": "dancetrack_val"},
}
NONRETIME = ("v_i2_L4qquVg0",)


def virtual_steps(tb: pd.DataFrame, seq: str, n_frames: int, cond: str) -> np.ndarray:
    """k[f] = virtual steps inserted before real frame f (1-based; index 0 unused)."""
    k = np.zeros(n_frames + 2, int)
    cond = cond.removesuffix("_kf")  # E14-A1: same insertion positions, predict-only steps
    if cond == "nominal" or any(seq.startswith(s) for s in NONRETIME):
        return k
    g = tb[tb.seq == seq].sort_values("frame")
    dt = np.diff(g.ts.values)
    if len(dt) == 0:
        return k
    kk = np.round(dt / dt.min()).astype(int) - 1  # before frame g.frame[i+1]
    frames = g.frame.values[1:]
    for f, n in zip(frames, kk):
        if n > 0 and f <= n_frames:
            k[f] += n
    if cond == "placebo":
        pos = np.flatnonzero(k)
        if len(pos) == 0:
            return k
        P = int(np.median(np.diff(pos))) if len(pos) > 1 else 2
        shift = max(1, P // 2)
        moved = np.zeros_like(k)
        for f in pos:
            moved[min(f + shift, n_frames)] += k[f]
        k = moved
    return k


def predict_only(adapter, name: str) -> None:
    if name == "arcsort":
        for tr in adapter.tracker.tracks:
            tr.kf.predict()
        return
    for tr in adapter.tracker.tracks:
        if name == "botsort":
            tr._refresh_noise_from_state()
        tr.state_estimator.predict()
        if name == "botsort":
            tr._clamp_state_bbox()


def make_adapter(name: str, cfg: dict):
    ct.SPORTSMOT_FPS = cfg["fps"]  # RoboflowAdapter reads this at construction (frame_rate)
    args = argparse.Namespace(config=str(cfg["config"]), emb_cache=str(cfg["emb"]), cmc_cache=str(cfg["cmc"]),
                              reid_weights=str(ARC / "weights/osnet_x0_25_msmt17.pt"), device="cuda")
    return ct.build_adapter(name, args)


def run(adapter, name: str, seqs: list[str], cfg: dict, tb: pd.DataFrame, cond: str, out: Path) -> None:
    tdir = out / name
    tdir.mkdir(parents=True, exist_ok=True)
    meta_f = tdir / "virtual_steps.json"
    meta = json.loads(meta_f.read_text()) if meta_f.exists() else {}
    for seq in seqs:
        of = tdir / f"{seq}.txt"
        if of.exists() and seq in meta:
            continue
        sdir = cfg["data"] / seq
        n = ct.read_seq_length(sdir)
        dets_by = load_detections(cfg["det"] / f"{seq}.txt", min_confidence=adapter.min_conf)
        k = virtual_steps(tb, seq, n, cond)
        adapter.begin_sequence(seq, sdir)
        is_arc = name == "arcsort"
        if is_arc:  # keep ARC-SORT's embedding-cache lookup on real frame ids
            fc2real: dict[int, int] = {}
            ec = adapter.tracker.embedding_computer
            if ec is not None:  # wrap the ORIGINAL method once per sequence (a re-wrap would chain across sequences)
                orig = ec.__dict__.get("_e14_orig_set_frame") or ec.set_frame
                ec._e14_orig_set_frame = orig
                ec.set_frame = lambda fc, _o=orig, _m=fc2real: _o(_m.get(fc, fc))
        empty = np.empty((0, 6))
        width = 6 if (sdir / "img1" / "000001.jpg").exists() else 8  # SportsMOT 6-digit, DanceTrack 8-digit names
        lines, prev = [], None
        t0 = time.time()
        for fid in range(1, n + 1):
            frame = cv2.imread(str(sdir / "img1" / f"{fid:0{width}d}.jpg")) if adapter.needs_frame else None
            if adapter.needs_frame and frame is None:
                raise FileNotFoundError(sdir / "img1" / f"{fid:0{width}d}.jpg")
            for _ in range(k[fid]):
                if cond.endswith("_kf"):  # E14-A1: advance motion filters only, touch no counters
                    predict_only(adapter, name)
                elif is_arc:
                    adapter.tracker.update(empty, cmc_affine=np.eye(2, 3))
                else:
                    adapter.update(empty, prev if prev is not None else frame)
            if is_arc:
                fc2real[adapter.tracker.frame_count + 1] = fid
            tracks = adapter.update(dets_by.get(fid, empty), frame)
            prev = frame
            for x1, y1, x2, y2, tid in tracks:
                lines.append(f"{fid},{int(tid)},{x1:.2f},{y1:.2f},{x2 - x1:.2f},{y2 - y1:.2f},1,-1,-1,-1")
        of.write_text("\n".join(lines) + ("\n" if lines else ""))
        meta[seq] = {"virtual_steps": int(k.sum()), "frames": n, "seconds": round(time.time() - t0, 2)}
        meta_f.write_text(json.dumps(meta, indent=1))
        print(f"[{cond}/{name}] {seq}: {n} frames, +{int(k.sum())} virtual, {len({l.split(',')[1] for l in lines})} ids",
              flush=True)


ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True, choices=list(DS))
ap.add_argument("--cond", required=True, choices=["nominal", "retimed", "placebo", "retimed_kf", "placebo_kf"])
ap.add_argument("--trackers", default="sort,bytetrack,ocsort,botsort,arcsort")
ap.add_argument("--seqs", default=None)
ap.add_argument("--out", default=str(ROOT / "results" / "E14"))
a = ap.parse_args()
cfg = DS[a.dataset]
tb = pd.read_csv(ROOT / "data" / "derived" / "timebase" / f"{cfg['tb']}.csv")  # CSV export of the parquet (no pyarrow in this env)
seqs = a.seqs.split(",") if a.seqs else (cfg["data"].parent / "val_seqmap.txt").read_text().split()[1:]
out = Path(a.out) / a.dataset / a.cond
for t in a.trackers.split(","):
    run(make_adapter(t, cfg), t, seqs, cfg, tb, a.cond, out)
print("DONE", a.dataset, a.cond)
