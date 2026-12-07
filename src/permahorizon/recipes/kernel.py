"""Recipe-only kernel K_{pi,m}(ell, delta) and the rival pseudo-occlusion dose (METRICS §4;
proposal P1 §3.2).

    K(ell, delta) = (S - ell - 2a)_+ * chi_shot(ell) * chi_fps(ell) * M_m(delta)

  S = (L - 1) * dt window span; a = k * dt visible margin; chi_shot = E_T[(1 - (ell + 2a)/T)_+]
  (episode inside one clip); chi_fps = min(1, ell / dt) (hidden interval sampled at least once);
  M_m(delta) = Pr[some post-reappearance object token is a target AND some pre-occlusion object token
  is context] under the official mask generator, for an object of footprint (w, h) patches that
  reappears displaced by delta patches. Both mask families used here are constant over the clip in
  time (tube: by construction; V-JEPA multiblock: temporal_scale 1.0), so only the spatial footprints
  matter. A V-JEPA window carries two independent target masks; validity = at least one valid.

Pseudo-occlusion (rival D_mask, Advisor condition 1): an object moving at image speed v across the
fixed mask is "hidden" while its whole footprint is masked. A *completed* pseudo-episode is a run of
fully masked tubelets bounded by not-fully-masked tubelets inside the window; its length counts
towards D_mask(Delta) if >= Delta.
"""
from __future__ import annotations

import numpy as np


def span(recipe: dict, frames: int | None = None) -> tuple[float, float, float]:
    """(dt, S, a) in seconds for a recipe (or one of its phases with `frames`)."""
    L = frames or recipe["frames"]
    dt = recipe.get("stride_frames", 1) / recipe["source_fps"]
    return dt, (L - 1) * dt, recipe.get("visible_margin_frames", 2) * dt


def ceiling(recipe: dict, frames: int | None = None) -> float:
    dt, S, a = span(recipe, frames)
    return S - 2 * a


def chi_shot(ell: np.ndarray, a: float, corpus: dict, corpora: dict, rng, n: int = 4000) -> np.ndarray:
    out = np.zeros_like(ell, dtype=float)
    for name, w in corpus.items():
        c = corpora[name]
        if c["kind"] == "fixed":
            T = np.full(n, c["T"])
        else:
            T = c["median"] * np.exp(c["sigma"] * rng.standard_normal(n))
        out += w * np.clip(1 - (ell[:, None] + 2 * a) / T[None], 0, None).mean(1)
    return out / sum(corpus.values())


def footprint_cells(x0: int, y0: int, w: int, h: int, G: int) -> tuple[np.ndarray, np.ndarray]:
    ys, xs = np.mgrid[y0:y0 + h, x0:x0 + w]
    keep = (ys >= 0) & (ys < G) & (xs >= 0) & (xs < G)
    return ys[keep], xs[keep]


def mask_validity(sampler, deltas: np.ndarray, fp_w: np.ndarray, fp_h: np.ndarray,
                  rng: np.random.Generator, n_mc: int = 2000) -> np.ndarray:
    """M(delta) for each delta (patch units); footprints drawn from (fp_w, fp_h) samples."""
    G = sampler.shape[1]
    res = np.zeros(len(deltas))
    masks = [sampler(rng) for _ in range(n_mc)]
    for i, d in enumerate(deltas):
        ok = 0
        for k in range(n_mc):
            j = rng.integers(len(fp_w))
            w, h = int(max(1, round(fp_w[j]))), int(max(1, round(fp_h[j])))
            x0, y0 = rng.integers(0, max(1, G - w + 1)), rng.integers(0, max(1, G - h + 1))
            th = rng.uniform(0, 2 * np.pi)
            dx, dy = int(round(d * np.cos(th))), int(round(d * np.sin(th)))
            py, px = footprint_cells(x0, y0, w, h, G)
            qy, qx = footprint_cells(x0 + dx, y0 + dy, w, h, G)
            if len(qy) == 0:  # reappeared outside the crop: no target token
                continue
            valid = False
            for m in masks[k]:
                sp = m[0]  # constant over time
                if sp[qy, qx].any() and (~sp[py, px]).any():
                    valid = True
                    break
            ok += valid
        res[i] = ok / n_mc
    return res


def pseudo_episodes(sampler, n_tub: int, dt_tub: float, speeds: np.ndarray, fp_w, fp_h,
                    rng: np.random.Generator, n_mc: int = 2000) -> np.ndarray:
    """Lengths (s) of completed pseudo-occlusion runs per window, pooled over n_mc windows (one
    object per window). Returns an array of run lengths; D_mask(Delta) = N_w * count(len >= Delta)/n_mc."""
    G = sampler.shape[1]
    runs = []
    for _ in range(n_mc):
        masks = sampler(rng)
        j = rng.integers(len(fp_w))
        w, h = int(max(1, round(fp_w[j]))), int(max(1, round(fp_h[j])))
        v = speeds[rng.integers(len(speeds))]  # patches per second
        th = rng.uniform(0, 2 * np.pi)
        p0 = np.array([rng.uniform(0, G - w), rng.uniform(0, G - h)])
        for m in masks:
            sp = m[0]
            hid = []
            for t in range(n_tub):
                x, y = p0 + v * t * dt_tub * np.array([np.cos(th), np.sin(th)])
                yy, xx = footprint_cells(int(round(x)), int(round(y)), w, h, G)
                hid.append(len(yy) > 0 and bool(sp[yy, xx].all()))
            hid = np.array(hid)
            # completed runs: True-runs with a False on both sides
            t = 0
            while t < n_tub:
                if hid[t]:
                    s0 = t
                    while t < n_tub and hid[t]:
                        t += 1
                    if s0 > 0 and t < n_tub:
                        runs.append((t - s0) * dt_tub)
                else:
                    t += 1
    return np.array(runs)
