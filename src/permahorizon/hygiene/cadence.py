"""Frame-cadence detection and re-timing (ARCHITECTURE §3.1, METRICS §6). Re-implements the council
pilot (pilots/council/retime_pilot.py) with tests.

SportsMOT's 25 fps frames show a 5-frame pattern consistent with 30->25 fps conversion: in every
5 output intervals one spans 2/30 s (a dropped source frame) and four span 1/30 s. The dropped
interval has a larger pixel frame difference, so folding the high-passed frame-difference series
by (interval index mod 5) over 5 s windows exposes its phase.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter

WIN = 125          # intervals per phase window (5 s at 25 fps)
PERIOD = 5
LAGS = (1, 4, 5, 6, 10)


def acf(x: np.ndarray, lags=LAGS) -> dict[int, float]:
    x = np.asarray(x, float) - np.mean(x)
    v = (x * x).mean() + 1e-12
    return {k: float((x[:-k] * x[k:]).mean() / v) if len(x) > k else float("nan") for k in lags}


def highpass(d: np.ndarray) -> np.ndarray:
    return d / (median_filter(d, size=11, mode="nearest") + 1e-6) - 1.0


def detect(d: np.ndarray, win: int = WIN) -> dict:
    """d[i] = mean |frame_{i+1} - frame_i| (interval i, 0-based). Returns detection flag, per-interval
    phase, per-window strength and the lag ACF of the high-passed series."""
    r = highpass(d)
    a = acf(r)
    detected = bool(a[5] > 0.2 and a[5] > a[4] + 0.15 and a[5] > a[6] + 0.15)
    phases = np.zeros(len(d), int)
    strength = []
    for s in range(0, len(d), win):
        seg = r[s:s + win]
        idx = np.arange(s, s + len(seg))
        fold = np.array([seg[idx % PERIOD == p].mean() if np.any(idx % PERIOD == p) else -np.inf
                         for p in range(PERIOD)])
        p = int(np.argmax(fold))
        phases[s:s + win] = p
        others = np.delete(fold, p)
        others = others[np.isfinite(others)]
        strength.append(float(fold[p] - np.median(others)) if len(others) else 0.0)
    return {"detected": detected, "acf": a, "phases": phases, "strength": strength,
            "phase_mode": int(np.bincount(phases).argmax()) if len(phases) else -1,
            "phase_changes": int((np.diff(phases) != 0).sum())}


def timestamps(n_frames: int, fps: float, phases: np.ndarray | None, detected: bool,
               src_fps: float = 30.0) -> np.ndarray:
    """Seconds per frame (index 0 = first frame). Detected: intervals at the drop phase last
    2/src_fps, the others 1/src_fps. Otherwise uniform 1/fps."""
    if not detected or phases is None:
        return np.arange(n_frames) / fps
    dt = np.full(n_frames - 1, 1.0 / src_fps)
    ii = np.arange(n_frames - 1)
    dt[(ii % PERIOD) == phases[: n_frames - 1]] = 2.0 / src_fps
    return np.concatenate([[0.0], np.cumsum(dt)])


def gt_accel(gt: np.ndarray, ts: np.ndarray, min_len: int = 40):
    """Signed box-centre acceleration (in box heights / s^2) per continuous track run, on time base
    ts (indexed by 0-based frame), plus (velocity, time) pairs for spectra."""
    acc, vel = [], []
    for tid in np.unique(gt[:, 1]):
        tr = gt[gt[:, 1] == tid]
        tr = tr[np.argsort(tr[:, 0])]
        f = tr[:, 0].astype(int) - 1
        for seg in np.split(np.arange(len(f)), np.where(np.diff(f) != 1)[0] + 1):
            if len(seg) < min_len:
                continue
            t = ts[f[seg]]
            h = np.median(tr[seg, 5])
            for c in ((tr[seg, 2] + tr[seg, 4] / 2) / h, (tr[seg, 3] + tr[seg, 5] / 2) / h):
                h1, h2 = t[1:-1] - t[:-2], t[2:] - t[1:-1]
                acc.append(2 * ((c[2:] - c[1:-1]) / h2 - (c[1:-1] - c[:-2]) / h1) / (h1 + h2))
                vel.append(((c[2:] - c[:-2]) / (h1 + h2), t[1:-1]))
    return acc, vel


def pooled_acf(series, lags=LAGS) -> dict[int, float]:
    num = {k: 0.0 for k in lags}
    den = 0.0
    for a in series:
        a = a - a.mean()
        den += (a * a).sum()
        for k in lags:
            if len(a) > k:
                num[k] += (a[:-k] * a[k:]).sum()
    return {k: float(num[k] / den) if den else float("nan") for k in lags}


def band_power(vel, fs: float, band=(3.5, 5.0), resample: bool = False) -> float:
    """Share of velocity variance in the stride band; non-uniform series are resampled to fs."""
    tot = inb = 0.0
    for v, t in vel:
        if resample:
            tt = np.arange(t[0], t[-1], 1 / fs)
            v = np.interp(tt, t, v)
        if len(v) < 64:
            continue
        v = v - v.mean()
        P = np.abs(np.fft.rfft(v * np.hanning(len(v)))) ** 2
        fr = np.fft.rfftfreq(len(v), 1 / fs)
        tot += P[1:].sum()
        inb += P[(fr >= band[0]) & (fr <= band[1])].sum()
    return float(inb / tot) if tot else float("nan")


def linear_triplet_fraction(gt: np.ndarray, tol: float = 1e-6) -> float:
    """Fraction of consecutive GT triplets whose centres lie on a constant-velocity line (MOT17
    keyframe-interpolation signature)."""
    lin = tot = 0
    for tid in np.unique(gt[:, 1]):
        tr = gt[gt[:, 1] == tid]
        tr = tr[np.argsort(tr[:, 0])]
        f = tr[:, 0]
        ok = (f[1:-1] - f[:-2] == 1) & (f[2:] - f[1:-1] == 1)
        c = tr[:, 2:4] + tr[:, 4:6] / 2
        second = np.abs(c[2:] - 2 * c[1:-1] + c[:-2]).max(1)
        moving = np.abs(c[2:] - c[:-2]).max(1) > 0
        sel = ok & moving
        tot += sel.sum()
        lin += (sel & (second <= tol + 1e-3)).sum()
    return float(lin / tot) if tot else float("nan")


def lag5_excess(a: dict[int, float]) -> float:
    """ACF at lag 5 above the mean of lags 4 and 6: the drop-cadence signature, insensitive to the
    smooth (broadband) autocorrelation of real motion."""
    return a[5] - 0.5 * (a[4] + a[6])


# ---- generalised drop cadence (any output period P with one doubled interval per period) ----
PERIODS = (2, 4, 5)   # 30->20 (P=2), 25->20 (P=4), 24->20 / 30->25 (P=5)


def lag_excess(a: dict[int, float], p: int) -> float:
    return a[p] - 0.5 * (a[p - 1] + a[p + 1])


def detect_period(d: np.ndarray, periods=PERIODS, win: int = WIN, thr: float = 0.2) -> dict:
    """Dominant drop period of a frame-difference series: the P in `periods` with the largest ACF
    excess over its neighbours; detected iff that excess > thr and ACF(P) > thr. Phase per window =
    argmax of the folded high-passed series (the doubled interval has the larger motion)."""
    r = highpass(d)
    a = acf(r, range(1, max(periods) + 2))
    ex = {p: lag_excess(a, p) for p in periods}
    p = max(ex, key=ex.get)
    detected = bool(ex[p] > thr and a[p] > thr)
    phases = np.zeros(len(d), int)
    for s in range(0, len(d), win):
        seg = r[s:s + win]
        idx = np.arange(s, s + len(seg))
        fold = [seg[idx % p == q].mean() if np.any(idx % p == q) else -np.inf for q in range(p)]
        phases[s:s + win] = int(np.argmax(fold))
    return {"period": p, "detected": detected, "excess": ex, "acf": a, "phases": phases,
            "phase_changes": int((np.diff(phases) != 0).sum())}


def timestamps_period(n_frames: int, fps: float, period: int, phases: np.ndarray | None,
                      detected: bool) -> np.ndarray:
    """One doubled source interval per `period` output intervals: source fps = fps*(P+1)/P.
    Total duration per period is preserved (P/fps)."""
    if not detected or phases is None:
        return np.arange(n_frames) / fps
    src = fps * (period + 1) / period
    dt = np.full(n_frames - 1, 1.0 / src)
    ii = np.arange(n_frames - 1)
    dt[(ii % period) == phases[: n_frames - 1]] = 2.0 / src
    return np.concatenate([[0.0], np.cumsum(dt)])
