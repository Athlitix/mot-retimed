"""Two composite-matched worlds and token masks (METRICS §2, ARCHITECTURE §3.4).

World X^(A): at every post sample where A is visible, A's own canonical crop is resized into A's box.
World X^(B): the same, with the candidate B's canonical crop. Both worlds go through the identical
crop -> canonical -> resize -> paste routine, so resampling blur and seams match; the pixels outside
A's post boxes are identical in the two worlds (and are the context).

Token masks: a token is in a tube if its patch cell overlaps the tube box in any frame of its
tubelet (any-overlap: every hidden pixel is masked, never only part of it).
"""
from __future__ import annotations

import cv2
import numpy as np


def paste(frames: np.ndarray, boxes: np.ndarray, crops: np.ndarray, post: np.ndarray) -> np.ndarray:
    out = frames.copy()
    S = frames.shape[1]
    for i in np.where(post & ~np.isnan(boxes[:, 0]))[0]:
        x, y, w, h = boxes[i]
        x0, y0 = int(round(x)), int(round(y))
        x1, y1 = int(round(x + w)), int(round(y + h))
        if x1 - x0 < 1 or y1 - y0 < 1:
            continue
        patch = cv2.resize(crops[i], (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
        cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(S, x1), min(S, y1)
        if cx1 <= cx0 or cy1 <= cy0:
            continue
        out[i, cy0:cy1, cx0:cx1] = patch[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
    return out


def worlds(pack: dict, idx: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, dict]:
    """(world A frames, world B frames, info) for the selected samples idx (default: all)."""
    idx = np.arange(len(pack["js"])) if idx is None else idx
    fr = pack["images"][idx]
    box = pack["a_box"][idx]
    post = pack["js"][idx] >= 0
    wa = paste(fr, box, pack["a_crop"][idx], post)
    wb = paste(fr, box, pack["b_crop"][idx], post)
    pre = (pack["js"][idx] < 0) & ~np.isnan(box[:, 0])
    return wa, wb, {"box": box, "post": post & ~np.isnan(box[:, 0]), "pre": pre}


def token_mask(boxes: np.ndarray, sel: np.ndarray, src_size: int, grid: int, tubelet: int,
               dilate: int = 0) -> np.ndarray:
    """Boolean (T//tubelet, grid, grid) mask of tokens overlapping boxes[i] for frames with sel[i].
    boxes are in src_size pixel coordinates."""
    T = len(boxes)
    m = np.zeros((T // tubelet, grid, grid), bool)
    cell = src_size / grid
    for i in np.where(sel)[0]:
        x, y, w, h = boxes[i]
        c0 = int(np.floor(x / cell)) - dilate
        r0 = int(np.floor(y / cell)) - dilate
        c1 = int(np.ceil((x + w) / cell)) + dilate
        r1 = int(np.ceil((y + h) / cell)) + dilate
        c0, r0 = max(0, c0), max(0, r0)
        c1, r1 = min(grid, c1), min(grid, r1)
        if c1 > c0 and r1 > r0 and i // tubelet < m.shape[0]:
            m[i // tubelet, r0:r1, c0:c1] = True
    return m


def texture_std(crops: np.ndarray, post: np.ndarray) -> float:
    """Mean per-crop grey-level std of the pasted crops (texture-variance stratifier, R4)."""
    c = crops[post]
    if len(c) == 0:
        return float("nan")
    g = c.astype(np.float32).mean(-1)
    return float(g.reshape(len(g), -1).std(1).mean())
