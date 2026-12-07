"""Dose and rival-explanation covariates per recipe (prereg §5(c); METRICS §4).

All curves are computed with the frozen forward-model code (recipes/dose.py, kernel.py) and the same
seed as `scripts/run_forward_model.py`, on the fine Δ grid of `prereg/predictions_v1.json`:
  dose       D_r(Δ)          completed-episode dose (= the frozen prediction)
  rate_only  Σ_phase D_phase/N_w,phase      drops N_w (nested rival, A6)
  span_only  Σ_phase E[cover·shot·fps·1(ℓ≥Δ)]  drops M_m and N_w (nested rival, A5+A6)
  dmask      D_mask(Δ)       mask pseudo-occlusion dose (non-nested rival)
plus the scalar rivals params (log #params), context (native evaluation span, s) and objective
(1 = JEPA, 0 = MAE).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ..recipes import dose as Dm
from ..recipes import kernel as K

ROOT = Path(__file__).resolve().parents[3]
NATIVE_SPAN = {"k400": 15 * 4 / 30, "ssv2": 15 * 2 / 12, "vj2": 63 * 0.25}


def curves(recipe_id: str, hazard: str, seed: int = 0, n_mc: int = 1000) -> dict:
    pred = json.loads((ROOT / "prereg" / "predictions_v1.json").read_text())
    F = np.array(pred["fine_grid_s"])
    corp = yaml.safe_load((ROOT / "configs" / "recipes" / "_corpora.yaml").read_text())
    ep = pd.read_parquet(ROOT / "data" / "derived" / "episodes" / "all_with_lookalike.parquet")
    hz = Dm.empirical_hazards(ep, 6000, np.random.default_rng(seed))[hazard]
    r = yaml.safe_load((ROOT / "configs" / "recipes" / f"{recipe_id}.yaml").read_text())
    out = Dm.dose_curve(r, hz, corp, F, np.random.default_rng(seed), n_mc_mask=n_mc)
    rate = sum(np.array(p["curve"]) / p["N_w"] for p in out["phases"])
    span = np.zeros(len(F))
    for ph in Dm.phases(r):
        dt, S, a = K.span(r, ph["frames"])
        k = (np.clip(S - hz.ell - 2 * a, 0, None) * K.chi_shot(hz.ell, a, r["corpus"], corp, np.random.default_rng(seed))
             * np.minimum(1.0, hz.ell / dt))
        span += np.array([np.mean(k * (hz.ell >= D)) for D in F])
    frozen = np.array(pred["recipes"][recipe_id][hazard]["D"])
    return {"grid": F, "dose": frozen, "dose_recomputed": out["D"], "rate_only": rate, "span_only": span,
            "dmask": np.array(pred["recipes"][recipe_id][hazard]["D_mask"]),
            "params": float(np.log(r["params_M"])), "objective": float(r["objective"] == "jepa")}


def at(curve: np.ndarray, grid: np.ndarray, ell: np.ndarray) -> np.ndarray:
    """Curve value at each episode's ℓ (log-interpolated; ℓ beyond the grid gets the last value)."""
    return np.interp(np.log(np.clip(ell, grid[0], grid[-1])), np.log(grid), curve)
