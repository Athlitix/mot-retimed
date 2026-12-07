#!/usr/bin/env python
"""Intervention statistic exactly as prereg §6 (Day-14 review R1(a)), reported under the Amendment 4 label
"instrument-insensitive (S-ctrl fail)": neither a positive nor a null claim is drawn from it.

  d_e,s = gain_π*(e, s) − gain_π_ctrl(e, s),  gain = s_full − s_abl (continuous margin gain)
  T     = mean over seeds of mean over episodes of d_e,s
  CI    = paired episode bootstrap, B = 10,000, episodes resampled jointly across arms and seeds;
          one-sided 97.5 % bound in the predicted direction (π* > π_ctrl).
Also printed: per-seed estimates and SD, per-arm gains, the step-0 anchor, π_ctrl − π_a on m4 (descriptive,
prereg §7), the per-arm S-ctrl beside every number (test, descriptive) and the dev inversion guard (A4 item 7)."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from permahorizon.law.stats import load_rows, reportable, sctrl_stats, usable

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (0, 1, 2)
LABEL = "instrument-insensitive (S-ctrl fail)"


def gains(model: str, win: str, ids: list[str], tag: str = "", split: str = "test") -> pd.Series:
    d = load_rows(model + tag, win, split)
    d = usable(d[reportable(d)])
    g = (d.s_full - d.s_abl).set_axis(d.episode_id.values)
    return g.reindex(ids)


def sctrl(model: str, win: str, split: str = "test", tag: str = "") -> dict:
    s = sctrl_stats(load_rows(model + tag, win, split), B=2000)
    return {k: s[k] for k in ("n", "margin_oracle", "lift_oracle", "pass_M", "pass_S", "label") if k in s}


def boot_T(A: np.ndarray, C: np.ndarray, B: int, seed: int) -> tuple[float, np.ndarray]:
    """A, C: (seeds, episodes) gains. Returns T and its bootstrap distribution (joint episode resampling)."""
    D = A - C
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, D.shape[1], (B, D.shape[1]))
    bs = np.array([D[:, i].mean() for i in idx])  # mean over seeds of mean over episodes (equal n per seed)
    return float(D.mean()), bs


ap = argparse.ArgumentParser()
ap.add_argument("--B", type=int, default=10000)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="docs/results/E9/intervention_stat.json")
a = ap.parse_args()

res = {"label": LABEL, "statistic": "prereg §6 T (continuous margin gain), one-sided 97.5 % bound", "windows": {}}
for win in ("m4", "m2", "m8"):
    ids = (ROOT / "docs" / "results" / "E1" / f"primary_set_{win}.txt").read_text().split()
    A = np.stack([gains(f"pi_star-s{s}-40k", win, ids).values for s in SEEDS])
    C = np.stack([gains(f"pi_ctrl-s{s}-40k", win, ids).values for s in SEEDS])
    keep = ~(np.isnan(A).any(0) | np.isnan(C).any(0))
    A, C = A[:, keep], C[:, keep]
    T, bs = boot_T(A, C, a.B, a.seed)
    per_seed = (A - C).mean(1)
    step0 = gains("vits-step0", win, ids).values[keep]
    w = {"n": int(keep.sum()), "n_dropped": int((~keep).sum()), "T": T,
         "lower_97_5": float(np.percentile(bs, 2.5)), "upper_97_5": float(np.percentile(bs, 97.5)),
         "p_one_sided_boot": float((bs <= 0).mean()), "pass_raw": bool(np.percentile(bs, 2.5) > 0),
         "per_seed": per_seed.tolist(), "per_seed_sd": float(per_seed.std(ddof=1)),
         "gain_pi_star": A.mean(1).tolist(), "gain_pi_ctrl": C.mean(1).tolist(), "gain_step0": float(step0.mean()),
         "sctrl_test_descriptive": {m: sctrl(m, win) for m in
                                    ["vits-step0"] + [f"{x}-s{s}-40k" for x in ("pi_star", "pi_ctrl") for s in SEEDS]}}
    if win == "m4":
        P = np.stack([gains(f"pi_a-s{s}-40k", win, ids).values for s in SEEDS])[:, keep]
        Tca, bca = boot_T(C, P, a.B, a.seed)
        w["pi_ctrl_minus_pi_a"] = {"T": Tca, "ci95": [float(np.percentile(bca, 2.5)), float(np.percentile(bca, 97.5))],
                                   "per_seed": (C - P).mean(1).tolist(), "gain_pi_a": P.mean(1).tolist()}
        w["sctrl_test_descriptive"] |= {f"pi_a-s{s}-40k": sctrl(f"pi_a-s{s}-40k", win) for s in SEEDS}
    res["windows"][win] = w
    print(win, json.dumps({k: v for k, v in w.items() if k != "sctrl_test_descriptive"}, default=float))

guard = {}
for arm in ("pi_star", "pi_ctrl", "pi_a"):
    s = sctrl(f"{arm}-s0-40k", "m4", "dev", "_a1")
    s["instrument_inverted"] = bool(s["margin_oracle"][2] < 0)
    guard[arm] = s
res["inversion_guard_dev_m4"] = guard
res["inversion_guard_any"] = any(g["instrument_inverted"] for g in guard.values())
print("guard", json.dumps(guard, default=float))
out = ROOT / a.out
out.write_text(json.dumps(res, indent=1, default=float))
print("wrote", out)
