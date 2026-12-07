#!/usr/bin/env python
"""Section 2 figure: (a) folded frame-difference profile per output-frame phase for one SportsMOT and
one DanceTrack sequence; (b) GT acceleration lag-P excess per drop-cadence sequence, nominal vs
re-timed clock; (c) CoTracker3 pixel tracks vs GT on the three named SportsMOT broadcasts."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from permahorizon.hygiene.cadence import detect_period, highpass

ROOT = Path(__file__).resolve().parents[2]
BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#777777"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "pdf.fonttype": 42, "ps.fonttype": 42,  # no Type 3 fonts (IEEE)
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888", "xtick.color": "#444", "ytick.color": "#444"})
fig, ax = plt.subplots(1, 3, figsize=(6.875, 2.75),  # = \textwidth: fonts print at true size
                       constrained_layout=True, gridspec_kw={"width_ratios": [1.1, 1, 1]})

# (a) folded profiles
for name, ds, c in (("v_0kUtTtmLaJA_c004", "sportsmot_val", BLUE), ("dancetrack0026", "dancetrack_val", ORANGE)):
    d = np.load(ROOT / "data" / "derived" / "framediff" / ds / f"{name}.npy")
    det = detect_period(d)
    P, r = det["period"], highpass(d)
    ph = det["phases"]
    rel = (np.arange(len(r)) - ph) % P
    prof = [r[rel == k].mean() for k in range(P)]
    x = np.arange(P)
    ax[0].plot(x, prof, "-o" if ds.startswith("s") else "--s", color=c, lw=2, ms=4, label=f"{'SportsMOT' if ds.startswith('s') else 'DanceTrack'} (P={P})")
ax[0].axhline(0, color="#bbb", lw=0.6)
ax[0].set(xlabel="interval phase (0 = drop)", ylabel="frame-difference excess",
          title="(a) one doubled interval per period")
ax[0].legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.32))

# (b) GT lag-P excess, nominal vs re-timed
s = pd.read_csv(ROOT / "docs" / "results" / "E2" / "summary.csv")
s = s[(s.P > 0) & s.gtR.notna()]
for ds, c, lab in (("sportsmot", BLUE, "SportsMOT (P=5)"), ("dancetrack", ORANGE, "DanceTrack (P=4,5)")):
    q = s[s.set.str.startswith(ds) & (s.P >= 4)]
    for _, row in q.iterrows():
        ax[1].plot([0, 1], [row.gtU, row.gtR], color=c, lw=0.8, alpha=0.6, ls="-" if ds == "sportsmot" else "--")
    ax[1].plot([], [], color=c, lw=1.5, ls="-" if ds == "sportsmot" else "--", label=f"{lab}, n={len(q)}")
ax[1].set(xticks=[0, 1], xticklabels=["nominal clock", "re-timed"], ylabel="GT accel. ACF excess at lag P",
          title="(b) the cadence is in the labels")
ax[1].axhline(0, color="#bbb", lw=0.6)
ax[1].legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)

# (c) CoTracker3 named clips
c3 = json.loads((ROOT / "docs" / "results" / "E2" / "cotracker3_named.json").read_text())
names = ["v_0kUtTtmLaJA_c004", "v_ITo3sCnpw_k_c012", "v_i2_L4qquVg0_c007"]
x = np.arange(len(names))
w = 0.2
for k, (key, c, lab) in enumerate((("nominal", BLUE, "pixels, nominal"), ("retimed", AQUA, "pixels, re-timed"),
                                   ("gt_nominal", GREY, "GT, nominal"), ("gt_retimed", ORANGE, "GT, re-timed"))):
    ax[2].bar(x + (k - 1.5) * w, [c3[n][key]["lag5_excess"] for n in names], w * 0.9, color=c, label=lab,
              hatch="////" if "retimed" in key else None, edgecolor="white", linewidth=0)  # 2nd cue besides colour
ax[2].set(xticks=x, xticklabels=["0kUtTt", "ITo3sC", "i2_L4q"], ylabel="lag-5 ACF excess",
          title="(c) CoTracker3 tracks vs GT")
ax[2].axhline(0, color="#bbb", lw=0.6)
ax[2].legend(frameon=False, fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2))
for ext in ("pdf", "png"):
    fig.savefig(ROOT / "paper" / "figures" / f"fig_section2.{ext}", dpi=200)
print("saved")
