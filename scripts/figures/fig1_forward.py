#!/usr/bin/env python
"""Fig. 1 (draft): forward-model dose curves from prereg/predictions_v1.json.
(a) D_r(Delta) under the DanceTrack-pool hazard for the distinct ledger recipes, ceilings marked;
(b) the intervention arms' continued dose on the pool corpus (per 1.28 M windows)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
d = json.loads((ROOT / "prereg" / "predictions_v1.json").read_text())
F = np.array(d["fine_grid_s"])
H = "dancetrack-pool"
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]  # validated (dataviz palette)
LS = ["-", "--", "-", "--", "-.", "-"]
series = [("videomae-base-short", "VideoMAE K400 800 ep"), ("videomae-base", "VideoMAE K400 1600 ep (B = L)"),
          ("videomae-base-short-ssv2", "VideoMAE SSv2 800 ep"), ("videomae-base-ssv2", "VideoMAE SSv2 2400 ep"),
          ("vjepa-vitl16", "V-JEPA v1"), ("vjepa2-vitl", "V-JEPA 2 (L = H = g)")]
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888", "axes.labelcolor": "#222", "xtick.color": "#444",
                     "ytick.color": "#444"})
fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.0), constrained_layout=True)
for (rid, lab), c, ls in zip(series, C, LS):
    D = np.array(d["recipes"][rid][H]["D"])
    m = D > 0
    ax[0].plot(F[m], D[m], color=c, lw=2, ls=ls, label=lab)
    ax[0].axvline(d["ceilings"][rid], color=c, lw=0.8, ls=":", alpha=0.8)
ax[0].set(xscale="log", yscale="log", xlabel="hidden duration Δ (s)", ylabel="dose $D_r(Δ)$ (completed episodes, λ=1)",
          title="(a) released recipes, DanceTrack-pool hazard")
ax[0].grid(True, which="major", color="#e6e6e6", lw=0.6)
ax[0].legend(frameon=False, fontsize=6.0, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
arms = [("pi_star", "π* (event-anchored)", C[1]), ("pi_ctrl", "π_ctrl (same offsets, random anchor)", C[0]),
        ("pi_a", "π_a (uniform 16×s4)", "#777777")]
for k, lab, c in arms:
    D = np.array(d["student"][k]["continued_D"])
    m = D > 0
    ax[1].plot(F[m], D[m], color=c, lw=2, label=lab)
ax[1].set(xscale="log", yscale="log", xlabel="hidden duration Δ (s)", ylabel="continued dose (40k steps × 32)",
          title="(b) intervention arms, pool corpus")
ax[1].grid(True, which="major", color="#e6e6e6", lw=0.6)
ax[1].legend(frameon=False, fontsize=6.0, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
for ext in ("pdf", "png"):
    fig.savefig(ROOT / "paper" / "figures" / f"fig1_forward.{ext}", dpi=200)
print("saved")
