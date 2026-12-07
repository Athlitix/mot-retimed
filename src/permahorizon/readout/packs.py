"""Episode packs: everything a read-out needs for one (episode, grid), model-agnostic and portable
to Kaggle (no access to the raw datasets there).

Contents (npz):
  frames      (T,) object array of JPEG bytes, 256x256 RGB square crops (q95)
  js          (T,) int sample offsets from t_r in grid steps;   fidx (T,) 1-based source frames
  times       (T,) seconds (re-timed)
  a_box       (T, 4) A's box in 256-crop pixels (x, y, w, h), NaN where A is not visible
  b_box_src   (T, 4) the candidate's box (same space) at the frame its crop came from
  a_crop      (T, CH, CW, 3) uint8 canonical crops of A  (post samples where A visible, else 0)
  b_crop      (T, CH, CW, 3) uint8 canonical crops of the candidate B
Crop source (decision 2026-10-19, smoke finding): both crops come from ONE source frame f* outside
the union of all grids' windows (so it is the same for every window), where A and B are both visible and each is >= 0.5 x max(w+,h+) away from b+. Both pasted
crops then carry equally foreign background; a same-frame A crop carries its own local background
and makes world A trivially more natural (VideoMAE A-ablated accuracy was 100% on the smoke set).
  meta        json: episode_id, grid, t_r, t_d, crop window, censoring info
The square crop has side = image height, horizontally centred between b- and b+ (clamped).
"""
from __future__ import annotations

import io
import json

import cv2
import numpy as np

from .windows import GRIDS, nearest_frames, place

SIDE = 256
CANON = (96, 48)  # canonical crop (h, w)


def _decode_half(b: bytes) -> np.ndarray:
    im = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_REDUCED_COLOR_2)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def _canon(img: np.ndarray, box) -> np.ndarray:
    H, W = img.shape[:2]
    x, y, w, h = box
    x0, y0 = int(max(0, np.floor(x))), int(max(0, np.floor(y)))
    x1, y1 = int(min(W, np.ceil(x + w))), int(min(H, np.ceil(y + h)))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return np.zeros((*CANON, 3), np.uint8)
    return cv2.resize(img[y0:y1, x0:x1], (CANON[1], CANON[0]), interpolation=cv2.INTER_AREA)


def source_frame(ep, boxes: dict, ts: np.ndarray, n_frames: int, t0: float, t1: float,
                 min_sep: float = 0.5) -> int | None:
    """Nearest frame outside [t0, t1] where A and B are both visible and both centres are at least
    min_sep * max(w+, h+) from b+'s centre (0.5: more than one box width for person boxes). None if
    no such frame exists (the episode is then excluded from every read-out)."""
    tid, bid = int(ep.track_id), int(ep.cand_B)
    cr = np.array([ep.xr + ep.wr / 2, ep.yr + ep.hr / 2])
    sep = min_sep * max(ep.wr, ep.hr)
    best, best_d = None, np.inf
    for f in range(1, n_frames + 1):
        t = ts[f]
        if t0 - 1e-9 <= t <= t1 + 1e-9 or (f, tid) not in boxes or (f, bid) not in boxes:
            continue
        a, b = boxes[(f, tid)], boxes[(f, bid)]
        if min(np.hypot(*(a[:2] + a[2:] / 2 - cr)), np.hypot(*(b[:2] + b[2:] / 2 - cr))) < sep:
            continue
        d = min(abs(t - t0), abs(t - t1))
        if d < best_d:
            best, best_d = f, d
    return best


def build_pack(ep, grid_name: str, ts: np.ndarray, boxes: dict, frame_bytes, n_frames: int) -> dict:
    """ep: read-out row (episode table); ts[f] seconds for f=1..N; boxes[(frame, id)] -> xywh in
    full-res pixels; frame_bytes(f) -> JPEG bytes. Returns the pack dict (see module doc)."""
    g = GRIDS[grid_name]
    t_r, t_d = float(ts[ep.f_r]), float(ts[ep.f_d])
    js = place(g, t_r, float(ts[1]), float(ts[n_frames]))
    times = t_r + js * g.dt
    fidx = nearest_frames(times, ts[: n_frames + 1])
    fidx[js == 0] = ep.f_r  # exact reappearance frame
    W, H = ep.width, ep.height
    s = 0.5  # half-resolution decode
    side = H * s
    cx = 0.5 * ((ep.xd + ep.wd / 2) + (ep.xr + ep.wr / 2)) * s
    if abs((ep.xr + ep.wr / 2) - (ep.xd + ep.wd / 2)) * s > side * 0.8:  # cannot hold both: favour b+
        cx = (ep.xr + ep.wr / 2) * s
    x0 = float(np.clip(cx - side / 2, 0, W * s - side))
    k = SIDE / side

    def to_crop(box):
        x, y, w, h = box
        return np.array([(x * s - x0) * k, y * s * k, w * s * k, h * s * k])

    tid, bid = int(ep.track_id), int(ep.cand_B)
    # one source frame per episode, outside the union of every grid's window (paired across windows)
    spans = [t_r + place(G, t_r, float(ts[1]), float(ts[n_frames]))[[0, -1]] * G.dt for G in GRIDS.values()]
    fstar = source_frame(ep, boxes, ts, n_frames, min(x[0] for x in spans), max(x[1] for x in spans))
    T = len(js)
    frames, a_box = [], np.full((T, 4), np.nan)
    b_box = np.full((T, 4), np.nan)
    a_crop = np.zeros((T, *CANON, 3), np.uint8)
    b_crop = np.zeros((T, *CANON, 3), np.uint8)
    cache: dict[int, np.ndarray] = {}

    def img(f):
        if f not in cache:
            cache[f] = _decode_half(frame_bytes(f))
        return cache[f]

    for i, (j, f) in enumerate(zip(js, fidx)):
        im = img(f)
        sq = cv2.resize(im[:, int(round(x0)):int(round(x0)) + int(round(side))], (SIDE, SIDE),
                        interpolation=cv2.INTER_AREA)
        frames.append(cv2.imencode(".jpg", cv2.cvtColor(sq, cv2.COLOR_RGB2BGR),
                                   [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes())
        if (f, tid) in boxes and (j >= 0 or f <= ep.f_d):
            a_box[i] = to_crop(boxes[(f, tid)])
        if j >= 0 and (f, tid) in boxes and fstar is not None:
            a_crop[i] = _canon(img(fstar), boxes[(fstar, tid)] * s)
            b_crop[i] = _canon(img(fstar), boxes[(fstar, bid)] * s)
            b_box[i] = to_crop(boxes[(fstar, bid)])
    n_pre = int(np.sum((js < 0) & ~np.isnan(a_box[:, 0])))
    meta = {"episode_id": ep.episode_id, "grid": grid_name, "t_r": t_r, "t_d": t_d, "x0": x0,
            "scale": k, "n_post": int(np.sum((js >= 0) & ~np.isnan(a_box[:, 0]))), "n_pre": n_pre,
            "censored": bool(n_pre == 0), "window_start": float(times[0]), "dt": g.dt,
            "f_star": fstar, "t_star_gap": None if fstar is None else float(
                min(abs(ts[fstar] - times[0]), abs(ts[fstar] - times[-1])))}
    return {"frames": np.array(frames, dtype=object), "js": js, "fidx": fidx, "times": times,
            "a_box": a_box, "b_box_src": b_box, "a_crop": a_crop, "b_crop": b_crop,
            "meta": json.dumps(meta)}


def save_pack(path, pack: dict) -> None:
    buf = io.BytesIO()
    np.savez_compressed(buf, **{k: v for k, v in pack.items()})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(buf.getvalue())
    tmp.replace(path)


def load_pack(path) -> dict:
    z = np.load(path, allow_pickle=True)
    d = {k: z[k] for k in z.files}
    d["meta"] = json.loads(str(d["meta"]))
    d["images"] = np.stack([cv2.cvtColor(cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR),
                                         cv2.COLOR_BGR2RGB) for b in d["frames"]])
    return d
