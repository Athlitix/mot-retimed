#!/usr/bin/env python
"""E3 forward model: recipe-only doses and predictions, computed before any model is evaluated.

For every ledger recipe (configs/recipes/*.yaml) and every hazard in H: D_r(Delta), the rival
D_mask(Delta), the data-free ceiling S - 2a, and the dose half-life (the summary 'predicted knee':
the Delta at which D_r falls to half its 0.1 s value). Orderings of half-lives across recipes are
compared between every pair of hazards by Kendall tau (gate G2: tau >= 0.9).

Student arms (intervention): base = ViT-S K400-1600 (VideoMAE K400 recipe, 1600 ep); continued
dose = steps x batch x (completed pool episodes with ell >= Delta per window, simulated with the
actual samplers on the pool ground truth) x mean tube-mask validity at the student's grid.

Writes prereg/predictions_v1.json and docs/results/E3/*.
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import kendalltau

from permahorizon.census.gt_io import list_sequences
from permahorizon.intervention.samplers import Sampler, Seq, windows_complete
from permahorizon.recipes import dose as Dm
from permahorizon.recipes import kernel as K
from permahorizon.recipes.masks import TubeSampler
from permahorizon.utils.provenance import write_provenance

ROOT = Path(__file__).resolve().parents[1]
BINS = np.array([0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4, 12.8])
FINE = np.geomspace(0.1, 18, 48)
LEDGER = ["videomae-base-short", "videomae-base", "videomae-base-short-ssv2", "videomae-base-ssv2",
          "videomae-large", "vjepa-vitl16", "vjepa2-vitl", "vjepa2-vith", "vjepa2-vitg"]
# frozen intervention budget (prereg item 7)
BUDGET = {"steps": 40000, "batch": 32, "frames": 16, "input": 160, "mask_ratio": 0.9}


def load(rid):
    return yaml.safe_load((ROOT / "configs" / "recipes" / f"{rid}.yaml").read_text())


def one(args):
    rid, hname, seed, n_mc = args
    rng = np.random.default_rng(seed)
    corp = yaml.safe_load((ROOT / "configs" / "recipes" / "_corpora.yaml").read_text())
    ep = pd.read_parquet(ROOT / "data" / "derived" / "episodes" / "all_with_lookalike.parquet")
    hz = Dm.empirical_hazards(ep, 6000, np.random.default_rng(seed))[hname]
    r = load(rid)
    out = Dm.dose_curve(r, hz, corp, FINE, rng, n_mc_mask=n_mc)
    dm = Dm.dmask_curve(r, hz, FINE, rng, n_mc=n_mc)
    return rid, hname, {"D": out["D"].tolist(), "D_mask": dm.tolist(),
                        "half_life": Dm.half_life(FINE, out["D"]),
                        "half_life_mask": Dm.half_life(FINE, dm),
                        "ceiling": max(p["ceiling"] for p in out["phases"]),
                        "phases": out["phases"]}


def student_arms(seed: int, n_windows: int) -> dict:
    ep = pd.read_parquet(ROOT / "data" / "derived" / "episodes" / "all_with_lookalike.parquet")
    pool = ep[ep.partition == "pool"]
    seqs = [Seq(s.name, s.length, s.fps) for ds in ("dancetrack", "sportsmot")
            for s in list_sequences(ds, "train") if s.name in set(pool.seq)]
    by = {}
    for e in pool.itertuples():
        by.setdefault(e.seq, []).append((e.f_d, e.f_r, e.ell))
    # mean tube-mask validity at the student's grid over pool episodes (delta, footprint)
    rng = np.random.default_rng(seed)
    G = BUDGET["input"] // 16
    ts = TubeSampler(BUDGET["frames"], G, BUDGET["mask_ratio"])
    M = K.mask_validity(ts, (pool.delta_norm.values * G)[:400], (pool.wr / pool.width).values * G,
                        (pool.hr / pool.height).values * G, rng, 300).mean()
    res = {"mask_validity_mean": float(M), "budget": BUDGET}
    for arm in ("pi_a", "pi_star", "pi_ctrl"):
        S = Sampler(arm, seqs, pool, seed)
        L = []
        for _ in range(n_windows):
            L += windows_complete(*S(), by)
        L = np.array(L)
        per_window = np.array([(L >= d).sum() / n_windows for d in FINE])
        res[arm] = {"per_window": per_window.tolist(),
                    "continued_D": (BUDGET["steps"] * BUDGET["batch"] * per_window * M).tolist(),
                    "n_episode_set": int(len(S.episodes)) if arm != "pi_a" else None}
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-mc", type=int, default=1000)
    ap.add_argument("--n-windows", type=int, default=20000)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    hazards = ["dancetrack-pool", "sportsmot-pool", "exp-0.3", "exp-0.5", "exp-1.0", "exp-2.0",
               "pareto-1.5", "pareto-2.5"]
    jobs = [(r, h, a.seed, a.n_mc) for r in LEDGER for h in hazards]
    with Pool(a.workers) as p:
        res = p.map(one, jobs)
    table = {(r, h): v for r, h, v in res}
    # student base dose (ViT-S K400-1600 = K400 recipe at 1600 ep) under each hazard
    base = {h: table[("videomae-base", h)] for h in hazards}
    arms = student_arms(a.seed, a.n_windows)
    # predicted knee = dose-threshold horizon at theta = THETA_K x geometric-mean ledger D(0.1 s)
    # under each hazard (lambda cancels); primary k = -1, sensitivity k = -2, 0 (all disclosed).
    # G2: Kendall tau-b over hazard pairs, horizons binned at 5% in log (practical ties).
    hz_theta = {h: float(np.exp(np.mean([np.log(table[(r, h)]["D"][0]) for r in LEDGER]))) for h in hazards}
    horizons, taus_by_k = {}, {}
    for k in (-2, -1, 0):
        hk = pd.DataFrame({h: [Dm.threshold_horizon(FINE, table[(r, h)]["D"], hz_theta[h] * 10 ** k)
                               for r in LEDGER] for h in hazards}, index=LEDGER)
        horizons[k] = hk
        q = lambda v: np.round(np.log(np.maximum(np.asarray(v), 1e-3)) / 0.05)  # noqa: E731
        taus_by_k[k] = {f"{h1}|{h2}": float(kendalltau(q(hk[h1]), q(hk[h2]))[0])
                        for h1, h2 in itertools.combinations(hazards, 2)}
    hl = horizons[-1]
    taus = taus_by_k[-1]
    tmin = min(taus.values())
    # predicted directions for the fixed-architecture contrasts (b): more dose -> longer horizon
    contrasts = {
        "videomae-base > videomae-base-short (1600 vs 800 ep, K400)": "D ratio 2.0 at every Delta",
        "videomae-base-ssv2 > videomae-base-short-ssv2 (2400 vs 800 ep, SSv2)": "D ratio 3.0 at every Delta",
        "pi_star > pi_ctrl (matched steps, Delta > 1 s)": "continued D ratio at 1.6 s = %.1f" % (
            arms["pi_star"]["continued_D"][int(np.searchsorted(FINE, 1.6))]
            / max(1e-9, arms["pi_ctrl"]["continued_D"][int(np.searchsorted(FINE, 1.6))])),
    }
    out_e3 = ROOT / "docs" / "results" / "E3"
    out_e3.mkdir(parents=True, exist_ok=True)
    rows = []
    for (r, h), v in table.items():
        Dbins = np.interp(np.log(BINS), np.log(FINE), v["D"])
        rows.append({"recipe": r, "hazard": h, "ceiling_s": v["ceiling"], "half_life_s": v["half_life"],
                     "half_life_mask_s": v["half_life_mask"],
                     **{f"D@{b}": d for b, d in zip(BINS, Dbins)},
                     **{f"Dmask@{b}": d for b, d in zip(BINS, np.interp(np.log(BINS), np.log(FINE), v["D_mask"]))}})
    pd.DataFrame(rows).to_csv(out_e3 / "forward_model.csv", index=False)
    for k, hk in horizons.items():
        hk.to_csv(out_e3 / f"horizon_theta1e{k}_by_hazard.csv")
    # student arms: base (K400-1600 recipe) under each hazard + continued pool dose (hazard-free)
    stud = {}
    for arm in ("pi_a", "pi_star", "pi_ctrl"):
        stud[arm] = {h: Dm.threshold_horizon(FINE, np.array(base[h]["D"]) + np.array(arms[arm]["continued_D"]),
                                             hz_theta[h] * 0.1) for h in hazards}
    pred = {"version": 1, "fine_grid_s": FINE.tolist(), "bins_s": BINS.tolist(), "ledger": LEDGER,
            "hazards": hazards, "lambda": 1.0,
            "recipes": {r: {h: {k: table[(r, h)][k] for k in ("D", "D_mask", "half_life", "half_life_mask", "ceiling")}
                            for h in hazards} for r in LEDGER},
            "dinov2-base": {"D": "0 at every Delta (single image)"},
            "student": {"base": {h: base[h]["D"] for h in hazards}, **arms},
            "predicted_knee": "dose-threshold horizon at theta = 0.1 x geometric-mean ledger D(0.1 s) per hazard",
            "theta_by_hazard_k0": hz_theta,
            "horizon_primary_k-1": {r: hl.loc[r].to_dict() for r in LEDGER},
            "horizon_median_range_k-1": {r: [float(np.median(hl.loc[r])), float(hl.loc[r].min()), float(hl.loc[r].max())] for r in LEDGER},
            "kendall_tau_by_k": {str(k): {"min": min(v.values()), "pairs": v} for k, v in taus_by_k.items()},
            "kendall_tau_min": tmin, "G2_pass": bool(tmin >= 0.9),
            "student_arm_horizon_k-1": stud,
            "half_life": {r: {h: table[(r, h)]["half_life"] for h in hazards} for r in LEDGER},
            "ceilings": {r: table[(r, hazards[0])]["ceiling"] for r in LEDGER},
            "predicted_contrasts_b": contrasts}
    (ROOT / "prereg").mkdir(exist_ok=True)
    (ROOT / "prereg" / "predictions_v1.json").write_text(json.dumps(pred, indent=1))
    write_provenance(out_e3, vars(a))
    print(hl.round(2).to_string())
    print({k: round(min(v.values()), 3) for k, v in taus_by_k.items()})
    print(pd.DataFrame(stud).round(2).to_string())
    print("Kendall tau min", round(tmin, 3), "G2", tmin >= 0.9)
    print(json.dumps(contrasts, indent=1))


if __name__ == "__main__":
    main()
