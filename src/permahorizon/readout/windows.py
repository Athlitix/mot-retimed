"""Read-out windows (ARCHITECTURE §3.4, METRICS §1).

A window is a grid of F sample times with spacing dt seconds on the re-timed clock, aligned so one
sample falls exactly at the reappearance time t_r. A quarter of the samples (P = F // 4) are at or
after t_r (the target tube); the rest are context before it. Near a sequence boundary the grid is
shifted by whole steps (keeping the t_r sample) and the post count changes accordingly.

Grid specs (`GRIDS`) are the pack-level frame grids; model windows (`WINDOWS`) select a contiguous
run of a grid's samples:
  m2   16 f over 2 s (dt 0.125)            matched window, every model
  m4   16 f over 4 s (dt 0.25)             matched window, every model (subset of g0250x64)
  k400 16 f, dt 4/30 s (2.13 s)            VideoMAE K400 native; V-JEPA v1 native (VideoMix2M, stride 4)
  ssv2 16 f, dt 2/12 s (2.67 s)            VideoMAE SSv2 native
  vj2  64 f, dt 0.25 s (16 s)              V-JEPA 2 native (64 f at 4 fps) [verify]
  m8   16 f over 8 s (dt 0.5)              secondary intervention window (Advisor prereg review R1): keeps
                                          1-6 s episodes uncensored; its span lies inside vj2's, so the
                                          crop-source union (packs.py) is unchanged
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Grid:
    name: str
    n: int
    dt: float

    @property
    def post(self) -> int:
        return self.n // 4


@dataclass(frozen=True)
class Window:
    name: str
    grid: str
    n: int        # frames fed to the model
    post: int     # samples at/after t_r (ideal)


GRIDS = {
    "g0125": Grid("g0125", 16, 0.125),
    "g0133": Grid("g0133", 16, 4 / 30),
    "g0167": Grid("g0167", 16, 2 / 12),
    "g0250x64": Grid("g0250x64", 64, 0.25),
    "g0500": Grid("g0500", 16, 0.5),
}
WINDOWS = {
    "m2": Window("m2", "g0125", 16, 4),
    "k400": Window("k400", "g0133", 16, 4),
    "ssv2": Window("ssv2", "g0167", 16, 4),
    "m4": Window("m4", "g0250x64", 16, 4),
    "vj2": Window("vj2", "g0250x64", 64, 16),
    "m8": Window("m8", "g0500", 16, 4),
}


def place(grid: Grid, t_r: float, t_start: float, t_end: float) -> np.ndarray:
    """Sample offsets j (in steps of dt from t_r) for the grid, shifted to fit [t_start, t_end]."""
    jmin, jmax = -(grid.n - grid.post), grid.post - 1
    while t_r + jmax * grid.dt > t_end + 1e-9 and jmax > 0:
        jmin, jmax = jmin - 1, jmax - 1
    while t_r + jmin * grid.dt < t_start - 1e-9 and jmax < grid.n:
        jmin, jmax = jmin + 1, jmax + 1
    return np.arange(jmin, jmax + 1)


def nearest_frames(times: np.ndarray, ts: np.ndarray) -> np.ndarray:
    """1-based frame index whose timestamp is nearest each time. ts[f] for f = 1..N (ts[0] unused)."""
    t = ts[1:]
    i = np.searchsorted(t, times)
    i = np.clip(i, 1, len(t) - 1)
    left_closer = (times - t[i - 1]) <= (t[i] - times)
    return np.where(left_closer, i - 1, i) + 1


def select(window: Window, js: np.ndarray) -> np.ndarray:
    """Indices into a grid's sample list (offsets js) for a model window: `window.n` consecutive
    samples keeping `window.post` at/after t_r when possible."""
    i0 = int(np.searchsorted(js, 0))  # index of the t_r sample
    start = i0 - (window.n - window.post)
    start = int(np.clip(start, 0, len(js) - window.n))
    return np.arange(start, start + window.n)
