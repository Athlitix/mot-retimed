"""Occlusion / out-of-view episodes from MOT ground truth (ARCHITECTURE §3.2, METRICS §1).

An episode is a GT identity absent for >= MIN_HIDDEN frames that returns. Rules frozen 2026-10-19
(Advisor review v1 #4, #9) plus the operational details in docs/DECISIONS.md (2026-10-20):
  - hidden duration ell = (ts[f_r] - ts[f_d]) * n/(n+1), n = hidden frames (seconds; = n/fps on a
    uniform base, and n times the local mean frame period on a re-timed one)
  - border touch: box within 5% of an image edge
  - oov iff (border(b-) or border(b+)) and the motion-propagated centre leaves the image:
      forward from b- (constant image velocity over the last <=5 visible frames, composed with the
      CMC affines) or backward from b+ (same, reversed), over the first min(n_hidden, 0.5 s) frames
  - candidate set at f_r: GT ids visible at f_r whose centre is within 2*max(w+, h+) of b+'s centre
    (the DINOv2-B top-3 confusers are added by census/lookalike.py)
  - delta_norm: |c(b+) - c(b-)| with x/W, y/H normalisation (image plane, what a tube mask sees)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

MIN_HIDDEN = 2
BORDER = 0.05
PROP_HORIZON_S = 0.5
VEL_FRAMES = 5


@dataclass(frozen=True)
class Episode:
    dataset: str
    split: str
    seq: str
    track_id: int
    cls: str            # "occ" | "oov"
    f_d: int            # last visible frame
    f_r: int            # first reappearance frame
    n_hidden: int
    t_d: float
    ell: float          # seconds, on the given time base
    xd: float; yd: float; wd: float; hd: float   # b- (pixels, xywh)
    xr: float; yr: float; wr: float; hr: float   # b+
    width: int
    height: int
    delta_norm: float
    border_d: bool
    border_r: bool
    exit_fwd: bool
    exit_bwd: bool
    n_near: int         # radius candidates
    near_ids: str       # comma-separated radius candidate ids
    visible_ids: str    # every other id visible at f_r (for the DINOv2 confuser step)
    time_base: str

    @property
    def episode_id(self) -> str:
        return f"{self.dataset}/{self.split}/{self.seq}/{self.track_id}/{self.f_d}-{self.f_r}"


def border(box: np.ndarray, W: int, H: int, m: float = BORDER) -> bool:
    x, y, w, h = box
    return bool(x < m * W or y < m * H or x + w > (1 - m) * W or y + h > (1 - m) * H)


def compose_path(p0: np.ndarray, v: np.ndarray, affines: list[np.ndarray]) -> np.ndarray:
    """Positions of a point that moves with image velocity v (px/frame) and is carried by the
    camera affines (prev->curr). Returns (len(affines), 2)."""
    out, p = [], p0.astype(float).copy()
    for A in affines:
        p = A[:, :2] @ p + A[:, 2] + v
        out.append(p.copy())
    return np.array(out).reshape(-1, 2)


def leaves(path: np.ndarray, W: int, H: int) -> bool:
    if len(path) == 0:
        return False
    return bool(((path[:, 0] < 0) | (path[:, 0] > W) | (path[:, 1] < 0) | (path[:, 1] > H)).any())


def _inv(A: np.ndarray) -> np.ndarray:
    M = np.vstack([A, [0, 0, 1]])
    return np.linalg.inv(M)[:2]


def extract_episodes(gt: np.ndarray, seq: str, dataset: str, split: str, W: int, H: int, fps: float,
                     ts: np.ndarray | None = None, cmc: dict | None = None,
                     time_base: str = "nominal") -> list[Episode]:
    """gt: (N, >=6) frame, id, x, y, w, h; ts: seconds indexed by frame (ts[f]), len >= max frame+1."""
    if ts is None:
        ts = np.arange(int(gt[:, 0].max()) + 2) / fps
    ident = np.eye(2, 3)
    aff = (lambda f: np.asarray(cmc.get(f, ident), float)) if cmc else (lambda f: ident)
    by_frame: dict[int, dict[int, np.ndarray]] = {}
    for r in gt:
        by_frame.setdefault(int(r[0]), {})[int(r[1])] = r[2:6]
    horizon = max(1, int(round(PROP_HORIZON_S * fps)))
    eps: list[Episode] = []
    for tid in np.unique(gt[:, 1]).astype(int):
        t = gt[gt[:, 1] == tid]
        t = t[np.argsort(t[:, 0])]
        f = t[:, 0].astype(int)
        boxes = t[:, 2:6]
        c = boxes[:, :2] + boxes[:, 2:] / 2
        for k in np.where(np.diff(f) > MIN_HIDDEN)[0]:
            fd, fr = f[k], f[k + 1]
            n_hidden = fr - fd - 1
            bd, br = boxes[k], boxes[k + 1]
            # forward propagation from b-
            j0 = max(0, k - VEL_FRAMES + 1)
            vf = (c[k] - c[j0]) / max(1, f[k] - f[j0]) if k > j0 and f[k] - f[j0] == k - j0 else np.zeros(2)
            n = min(n_hidden, horizon)
            pf = compose_path(c[k], vf, [aff(fd + i) for i in range(1, n + 1)])
            # backward propagation from b+ (inverse affines, reversed velocity)
            j1 = min(len(f) - 1, k + 1 + VEL_FRAMES - 1)
            vb = (c[k + 1] - c[j1]) / max(1, f[j1] - f[k + 1]) if j1 > k + 1 and f[j1] - f[k + 1] == j1 - k - 1 \
                else np.zeros(2)
            pb = compose_path(c[k + 1], vb, [_inv(aff(fr - i)) for i in range(0, n)])
            b_d, b_r = border(bd, W, H), border(br, W, H)
            ex_f, ex_b = leaves(pf, W, H), leaves(pb, W, H)
            cls = "oov" if (b_d or b_r) and (ex_f or ex_b) else "occ"
            others = {i: b for i, b in by_frame.get(fr, {}).items() if i != tid}
            cr = br[:2] + br[2:] / 2
            rad = 2 * max(br[2], br[3])
            near = sorted(i for i, b in others.items() if np.hypot(*(b[:2] + b[2:] / 2 - cr)) <= rad)
            dn = float(np.hypot((c[k + 1][0] - c[k][0]) / W, (c[k + 1][1] - c[k][1]) / H))
            eps.append(Episode(
                dataset, split, seq, int(tid), cls, int(fd), int(fr), int(n_hidden),
                float(ts[fd]), float((ts[fr] - ts[fd]) * n_hidden / (n_hidden + 1)),
                *map(float, bd), *map(float, br), W, H, dn, b_d, b_r, ex_f, ex_b,
                len(near), ",".join(map(str, near)), ",".join(map(str, sorted(others))), time_base))
    return eps


def to_frame(eps: list[Episode]):
    import pandas as pd
    df = pd.DataFrame([asdict(e) for e in eps])
    if len(df):
        df.insert(0, "episode_id", [e.episode_id for e in eps])
    return df


BIN_EDGES = np.array([0.07, 0.14, 0.28, 0.57, 1.13, 2.26, 4.5, 9.0, 18.0])
BIN_CENTRES = np.array([0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4, 12.8])


def delta_bin(ell: np.ndarray) -> np.ndarray:
    """Index into BIN_CENTRES (-1 below the first edge, 8 at/above the last: both out of range)."""
    return np.digitize(ell, BIN_EDGES) - 1
