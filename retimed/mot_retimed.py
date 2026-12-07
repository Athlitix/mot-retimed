"""Load the re-timed clocks of DanceTrack and SportsMOT (numpy only).

    from mot_retimed import load_clock
    ts = load_clock("sportsmot", "val")["v_00HRwkvvjtQ_c005"]   # ts[i] = time in seconds of frame i + 1
    dt = ts[1:] - ts[:-1]                                         # use this instead of 1 / fps

Timestamps start at 0 for frame 1. On a sequence with a detected frame drop, one interval per period is twice
the source interval (for example 2/30 s among 1/30 s intervals); elsewhere the clock is uniform at the nominal fps.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATASETS = ("dancetrack", "sportsmot")
SPLITS = ("train", "val")


def load_sequences(dataset: str) -> dict[str, dict]:
    """Per-sequence audit record (retimed/<dataset>/sequences.csv), keyed by sequence name."""
    with open(HERE / dataset / "sequences.csv", newline="") as f:
        return {r["seq"]: r for r in csv.DictReader(f)}


def load_clock(dataset: str, split: str, safe: bool = True) -> dict[str, np.ndarray]:
    """Return {sequence: timestamps in seconds, one per frame, frame 1 first}.

    safe=True (default) returns the nominal uniform clock for sequences whose re-timing was refuted by point
    tracks (status "retiming_refuted" in sequences.csv). safe=False returns the detected clock for every
    sequence, as used for the hidden durations in the paper."""
    if dataset not in DATASETS or split not in SPLITS:
        raise ValueError(f"dataset in {DATASETS}, split in {SPLITS}")
    out: dict[str, list[float]] = {}
    with open(HERE / dataset / f"clock_{split}.csv", newline="") as f:
        for r in csv.DictReader(f):
            out.setdefault(r["seq"], []).append(float(r["ts"]))
    clocks = {k: np.asarray(v) for k, v in out.items()}
    if safe:
        for seq, rec in load_sequences(dataset).items():
            if seq in clocks and rec["status"] == "retiming_refuted":
                clocks[seq] = np.arange(len(clocks[seq])) / float(rec["nominal_fps"])
    return clocks


def virtual_steps(ts: np.ndarray) -> np.ndarray:
    """k[i] = number of extra motion-model predict steps to run before frame i + 1 (0 for frame 1).

    This is the tracker re-timing of the paper: one extra predict-only step per dropped source frame."""
    dt = np.diff(ts)
    k = np.zeros(len(ts), int)
    if len(dt):
        k[1:] = np.round(dt / dt.min()).astype(int) - 1
    return k
