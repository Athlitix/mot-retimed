"""Window samplers for the label-free intervention (ARCHITECTURE §3.5; prereg item 7).

All three arms return 16 frame indices into one sequence of the *pool* corpus (DanceTrack-train-pool
+ SportsMOT-train-pool). Only episode timestamps are used; no identity enters the loss.

  pi_a     uniform: 16 frames at native stride 4, uniformly random start.
  pi_star  event-anchored: draw a pool episode e with w(e) ∝ 1[ell_e <= H*] / D_hat_pi_a(ell_e)
           (clipped at the 99th weight percentile; D_hat = pi_a's per-window completion dose
           density at ell on the pool, so the resulting dose is flat in ell up to H* = 6 s), then
           5 frames at stride 4 ending at f_d, 6 frames at geometric offsets inside (f_d, f_r), and
           5 frames at stride 4 starting at f_r.
  pi_ctrl  the identical offset pattern (same ell draw from pi_star's weighted ell distribution)
           anchored at a uniformly random time drawn from a fixed anchor set of the same
           cardinality as pi_star's episode set (sampled once per seed): same temporal-resolution
           statistics and the same number of distinct windows, but no completed episode by
           construction (only by chance).
The 8-frame fallback layout (3+3+2) is `layout(n_pre=3, n_mid=3, n_post=2)`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

STRIDE = 4
H_STAR = 6.0


@dataclass
class Seq:
    name: str
    n: int            # frames
    fps: float


def offsets(gap: int, n_pre: int = 5, n_mid: int = 6, n_post: int = 5, stride: int = STRIDE) -> np.ndarray:
    """Frame offsets relative to f_d for an episode whose reappearance is `gap` frames after f_d."""
    pre = -stride * np.arange(n_pre - 1, -1, -1)                       # ..., -4, 0  (ends at f_d)
    if gap > 1:
        g = np.geomspace(1, gap - 1, n_mid) if gap > 2 else np.ones(n_mid)
        mid = np.clip(np.round(g), 1, gap - 1).astype(int)
    else:
        mid = np.zeros(n_mid, int)
    post = gap + stride * np.arange(n_post)                            # f_r, f_r+4, ...
    return np.concatenate([pre, mid, post])


class Sampler:
    def __init__(self, arm: str, seqs: list[Seq], episodes: pd.DataFrame, seed: int,
                 n_frames: int = 16, layout=(5, 6, 5)):
        self.arm, self.seqs, self.rng = arm, seqs, np.random.default_rng(seed)
        self.n_frames, self.layout = n_frames, layout
        self.by_name = {s.name: s for s in seqs}
        ep = episodes[(episodes.ell <= H_STAR) & episodes.seq.isin(self.by_name)].reset_index(drop=True)
        self.episodes = ep
        self.weights = star_weights(ep, seqs)
        if arm == "pi_ctrl":
            # fixed anchor set, same cardinality as the pi_star episode set
            lens = np.array([s.n for s in seqs], float)
            si = self.rng.choice(len(seqs), size=len(ep), p=lens / lens.sum())
            self.anchors = [(seqs[i].name, int(self.rng.integers(1, seqs[i].n + 1))) for i in si]

    def draw_gap(self) -> tuple[str, int, int]:
        """(seq, f_d, gap_frames) of a pi_star-weighted episode."""
        i = self.rng.choice(len(self.episodes), p=self.weights)
        e = self.episodes.iloc[i]
        return e.seq, int(e.f_d), int(e.f_r - e.f_d)

    def __call__(self) -> tuple[str, np.ndarray]:
        if self.arm == "pi_a":
            s = self.seqs[self.rng.choice(len(self.seqs), p=self._len_p())]
            span = STRIDE * (self.n_frames - 1)
            start = int(self.rng.integers(1, max(2, s.n - span + 1)))
            return s.name, np.clip(start + STRIDE * np.arange(self.n_frames), 1, s.n)
        seq, fd, gap = self.draw_gap()
        off = offsets(gap, *self.layout)
        if self.arm == "pi_star":
            s = self.by_name[seq]
            return seq, np.clip(fd + off, 1, s.n)
        name, anchor = self.anchors[int(self.rng.integers(len(self.anchors)))]
        s = self.by_name[name]
        lo, hi = -off.min() + 1, s.n - off.max()
        fd = int(np.clip(anchor, lo, max(lo, hi)))
        return name, np.clip(fd + off, 1, s.n)

    def _len_p(self):
        if not hasattr(self, "_lp"):
            lens = np.array([s.n for s in self.seqs], float)
            self._lp = lens / lens.sum()
        return self._lp


def completion_density(ep: pd.DataFrame, seqs: list[Seq], n_frames: int = 16, stride: int = STRIDE):
    """Per-episode probability that a uniform pi_a window (n_frames at stride) completes it: needs a
    sampled frame <= f_d, one inside (f_d, f_r) and one >= f_r, within the window. Closed form over
    window starts (uniform)."""
    lens = {s.name: s.n for s in seqs}
    span = stride * (n_frames - 1)
    out = np.zeros(len(ep))
    for i, e in enumerate(ep.itertuples()):
        n = lens[e.seq]
        starts = np.arange(1, max(2, n - span + 1))
        fr = starts[:, None] + stride * np.arange(n_frames)[None]
        ok = (fr <= e.f_d).any(1) & ((fr > e.f_d) & (fr < e.f_r)).any(1) & (fr >= e.f_r).any(1)
        out[i] = ok.mean()
    return out


def star_weights(ep: pd.DataFrame, seqs: list[Seq]) -> np.ndarray:
    """w(e) ∝ 1 / D_hat_pi_a(ell_e): D_hat is pi_a's completion density, smoothed over ell in
    log-bins (episodes pi_a can never complete get the weight of their bin's completable mean)."""
    c = completion_density(ep, seqs)
    lb = np.digitize(np.log(np.maximum(ep.ell.values, 1e-3)), np.linspace(np.log(0.07), np.log(H_STAR), 13))
    dens = pd.Series(c).groupby(lb).transform("mean").values
    floor = np.percentile(dens[dens > 0], 1) if (dens > 0).any() else 1.0
    w = 1.0 / np.maximum(dens, floor)
    w = np.minimum(w, np.percentile(w, 99))
    return w / w.sum()


def windows_complete(name: str, frames: np.ndarray, ep_by_seq: dict) -> list[float]:
    """Durations of pool episodes completed by a sampled frame set (dose bookkeeping)."""
    out = []
    for e in ep_by_seq.get(name, []):
        if (frames <= e[0]).any() and ((frames > e[0]) & (frames < e[1])).any() and (frames >= e[1]).any():
            out.append(e[2])
    return out
