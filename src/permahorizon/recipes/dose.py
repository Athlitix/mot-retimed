"""Dose under a hazard family (METRICS §4; ARCHITECTURE §3.3).

    D_r(Delta)    = N_w * lambda * E_e[ K(ell_e, delta_e) * 1(ell_e >= Delta) ]        (completed episodes)
    D_mask(Delta) = N_w * E[ #completed pseudo-occlusion runs of length >= Delta per window ]

Episodes e = (ell, delta, footprint) are drawn from a hazard. The pretraining corpus hazard is
unknown, so predictions are reported under the family H:
  dancetrack-pool, sportsmot-pool          empirical (ell, delta, footprint) of the *pool* train
                                           sequences (never the read-out episodes; review v1 rec. 5)
  exp-0.3/0.5/1/2, pareto-1.5/2.5          ell ~ Exp(mu) or Pareto(alpha, x_m = 0.1 s); delta = v * ell
                                           with v and the footprint resampled from the pooled
                                           empirical episodes (normalised image units / s).
lambda (episode onsets per second) is common to all recipes (= 1, relative units), so it cancels in
every ordering and enters the law only through the fitted alpha.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import kernel as K


@dataclass
class Hazard:
    name: str
    ell: np.ndarray        # seconds
    delta: np.ndarray      # normalised image units
    fp_w: np.ndarray       # normalised box width
    fp_h: np.ndarray       # normalised box height


def empirical_hazards(episodes: pd.DataFrame, n: int, rng) -> dict[str, Hazard]:
    pool = episodes[episodes.partition == "pool"]
    out = {}
    for ds in ("dancetrack", "sportsmot"):
        e = pool[pool.dataset == ds]
        i = rng.integers(0, len(e), n)
        out[f"{ds}-pool"] = Hazard(f"{ds}-pool", e.ell.values[i], e.delta_norm.values[i],
                                   (e.wr / e.width).values[i], (e.hr / e.height).values[i])
    # speeds and footprints for the parametric members (pooled, episodes >= 0.3 s)
    e = pool[pool.ell >= 0.3]
    v = (e.delta_norm / e.ell).values
    fw, fh = (e.wr / e.width).values, (e.hr / e.height).values
    for mu in (0.3, 0.5, 1.0, 2.0):
        ell = rng.exponential(mu, n)
        j = rng.integers(0, len(e), n)
        out[f"exp-{mu}"] = Hazard(f"exp-{mu}", ell, v[j] * ell, fw[j], fh[j])
    for al in (1.5, 2.5):
        ell = 0.1 * (1 + rng.pareto(al, n))
        j = rng.integers(0, len(e), n)
        out[f"pareto-{al}"] = Hazard(f"pareto-{al}", ell, v[j] * ell, fw[j], fh[j])
    return out


def phases(recipe: dict) -> list[dict]:
    """[(frames, N_w)] per training phase."""
    if "phases" in recipe:
        return [{"frames": p["frames"], "N_w": p["iterations"] * p["batch"]} for p in recipe["phases"]]
    if "iterations" in recipe:
        return [{"frames": recipe["frames"], "N_w": recipe["iterations"] * recipe["batch"]}]
    return [{"frames": recipe["frames"], "N_w": recipe["epochs"] * recipe["windows_per_epoch"]}]


def dose_curve(recipe: dict, hz: Hazard, corpora: dict, deltas: np.ndarray, rng,
               n_mc_mask: int = 1500, delta_grid=None) -> dict:
    """D_r(Delta) for Delta in `deltas`, plus its components, summed over training phases."""
    from .masks import sampler_for
    G = recipe["mask"]["input"] // recipe["mask"]["patch"]
    d_patch = hz.delta * G
    fw, fh = hz.fp_w * G, hz.fp_h * G
    delta_grid = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 12]) if delta_grid is None else delta_grid
    total = np.zeros(len(deltas))
    parts = []
    for ph in phases(recipe):
        dt, S, a = K.span(recipe, ph["frames"])
        sampler = sampler_for(recipe, ph["frames"])
        Mg = K.mask_validity(sampler, delta_grid, fw, fh, rng, n_mc_mask)
        M = np.interp(np.clip(d_patch, 0, delta_grid[-1]), delta_grid, Mg)
        cover = np.clip(S - hz.ell - 2 * a, 0, None)
        shot = K.chi_shot(hz.ell, a, recipe["corpus"], corpora, rng)
        fps = np.minimum(1.0, hz.ell / dt)
        k = cover * shot * fps * M
        curve = np.array([ph["N_w"] * np.mean(k * (hz.ell >= D)) for D in deltas])
        total += curve
        parts.append({"frames": ph["frames"], "N_w": ph["N_w"], "S": S, "a": a, "dt": dt,
                      "ceiling": S - 2 * a, "M_grid": Mg.tolist(), "curve": curve.tolist()})
    return {"D": total, "phases": parts}


def dmask_curve(recipe: dict, hz: Hazard, deltas: np.ndarray, rng, n_mc: int = 1500) -> np.ndarray:
    from .masks import sampler_for
    G = recipe["mask"]["input"] // recipe["mask"]["patch"]
    speeds = (hz.delta / np.maximum(hz.ell, 1e-3)) * G
    fw, fh = hz.fp_w * G, hz.fp_h * G
    total = np.zeros(len(deltas))
    for ph in phases(recipe):
        dt, S, a = K.span(recipe, ph["frames"])
        tub = recipe["mask"]["tubelet"]
        sampler = sampler_for(recipe, ph["frames"])
        runs = K.pseudo_episodes(sampler, ph["frames"] // tub, dt * tub, speeds, fw, fh, rng, n_mc)
        total += np.array([ph["N_w"] * (runs >= D).sum() / n_mc for D in deltas])
    return total


def half_life(deltas: np.ndarray, D: np.ndarray) -> float:
    """Smallest Delta at which D falls to half of D(deltas[0]) (log-interpolated); inf if never."""
    if D[0] <= 0:
        return 0.0
    target = 0.5 * D[0]
    below = np.where(D <= target)[0]
    if len(below) == 0:
        return float("inf")
    i = below[0]
    if i == 0:
        return float(deltas[0])
    x0, x1 = np.log(deltas[i - 1]), np.log(deltas[i])
    y0, y1 = D[i - 1], D[i]
    f = (y0 - target) / max(y0 - y1, 1e-12)
    return float(np.exp(x0 + f * (x1 - x0)))


def threshold_horizon(grid: np.ndarray, D: np.ndarray, theta: float) -> float:
    """Dose-threshold horizon: the largest Delta with D(Delta) >= theta (log-interpolated);
    0 if D(grid[0]) < theta, grid[-1] if D never falls below theta. The predicted knee summary
    (prereg §1): unlike the half-life it carries N_w, so 800 vs 1600 epochs differ."""
    D = np.asarray(D, float)
    ok = np.where(D >= theta)[0]
    if len(ok) == 0:
        return 0.0
    i = ok[-1]
    if i == len(D) - 1:
        return float(grid[-1])
    y0, y1 = D[i], D[i + 1]
    f = 0.0 if y1 <= 0 else (np.log(y0) - np.log(theta)) / (np.log(y0) - np.log(y1))
    return float(np.exp(np.log(grid[i]) + f * (np.log(grid[i + 1]) - np.log(grid[i]))))
