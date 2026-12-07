#!/usr/bin/env python
"""Ledger figure (frozen numbers, tag numbers-frozen): (a) per-bin margin gain vs hidden duration for the
strongest VideoMAE row and V-JEPA 2-L at the matched m2 window, 95 % episode-bootstrap bands, with each row's dev
S-ctrl oracle margin as the instrument's reference scale; (b) pre-registered predicted horizon vs measured pooled
margin gain as a fraction of the dev oracle margin (m2, every video model; 95 % interval)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
E8 = ROOT / "docs" / "results" / "E8"
BLUE, ORANGE, AQUA, GREY, PINK = "#2a78d6", "#eb6834", "#1baf7a", "#777777", "#d6609e"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "pdf.fonttype": 42, "ps.fonttype": 42,  # no Type 3 fonts (IEEE)
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888", "xtick.color": "#444", "ytick.color": "#444"})
pb = pd.read_csv(E8 / "per_bin_test.csv")
rows = pd.read_csv(E8 / "rows.csv")
pred = json.loads((ROOT / "prereg" / "predictions_v1.json").read_text())["horizon_median_range_k-1"]  # [median over hazards, min, max]
fig, ax = plt.subplots(1, 2, figsize=(6.875, 2.45), constrained_layout=True, gridspec_kw={"width_ratios": [1, 1.15]})

# (a) the probe (schematic); the former per-bin panel is written separately as fig_perbin (Appendix B)
import sys  # noqa: E402
sys.path.insert(0, str(ROOT / "scripts" / "figures"))
from fig_probe import draw_probe  # noqa: E402
draw_probe(ax[0])
ax[0].set_title("(a) the probe: three contexts, two worlds")

# (b) predicted horizon vs measured fraction of the oracle
fam = {"videomae-base-short": ("K400-800", BLUE), "videomae-base": ("K400-1600", BLUE),
       "videomae-large": ("K400-1600 L", BLUE), "videomae-base-short-ssv2": ("SSv2-800", ORANGE),
       "videomae-base-ssv2": ("SSv2-2400", ORANGE), "vjepa-vitl16": ("V-JEPA", PINK),
       "vjepa2-vitl": ("V-JEPA 2-L", AQUA), "vjepa2-vith": ("V-JEPA 2-H", AQUA), "vjepa2-vitg": ("V-JEPA 2-g", AQUA)}
OFF = {"videomae-base-short": (-3, 2, "right"), "videomae-base": (-2, 2, "right"), "videomae-large": (3, -2, "left"),
       "videomae-base-short-ssv2": (-6, 2, "right"), "videomae-base-ssv2": (3, 2, "left"), "vjepa-vitl16": (-4, -2, "right"),
       "vjepa2-vitl": (-3, 2, "right"), "vjepa2-vith": (0, -2, "center"), "vjepa2-vitg": (3, 2, "left")}
jit = {"videomae-base-short-ssv2": 0.92, "videomae-base": 0.97, "videomae-large": 1.03, "vjepa2-vitl": 0.9, "vjepa2-vith": 1.0, "vjepa2-vitg": 1.1}
for m, (lab, c) in fam.items():
    r = rows[(rows.model == m) & (rows.window == "m2")].iloc[0]
    o = r.oracle_margin_dev
    y, lo, hi = r.pooled_margin / o, (r.pooled_margin - 1.96 * r.se) / o, (r.pooled_margin + 1.96 * r.se) / o
    x = pred[m][0] * jit.get(m, 1.0)
    ok = r.label == "ok"
    ax[1].plot([x, x], [lo, hi], color=c, lw=1.0, alpha=0.8)
    ax[1].plot([pred[m][1], pred[m][2]], [y, y], color=c, lw=0.6, alpha=0.35)
    mk = "^" if m in ("vjepa2-vith", "vjepa2-vitg") else "o"  # read on the high-ambiguity tercile only
    ax[1].plot(x, y, mk, ms=4.5, color=c if ok else "white", mec=c, mew=1.2)
    dx, dy, ha = OFF.get(m, (0, 2, "center"))
    ax[1].annotate(lab, (x, hi if dy > 0 else lo), textcoords="offset points", xytext=(dx, dy), ha=ha,
                   va="bottom" if dy > 0 else "top", fontsize=6.5, color=c)
ax[1].axhline(0, color="#bbb", lw=0.6)
ax[1].set_xscale("log")
ax[1].set_xticks([0.2, 0.5, 1, 2, 5, 7], ["0.2", "0.5", "1", "2", "5", "7"])
ax[1].set_xlim(0.14, 8.5)
ax[1].set_ylim(-0.2, 0.3)
ax[1].minorticks_off()
ax[1].set(xlabel="predicted horizon (s): median, range over 8 assumptions",
          ylabel="pooled margin gain / dev oracle", title="(b) prediction vs measurement (m2)")
ax[1].plot([], [], "o", color=GREY, ms=4, label="S-ctrl ok")
ax[1].plot([], [], "o", color="white", mec=GREY, ms=4, label="sign test fail")
ax[1].plot([], [], "^", color=GREY, ms=4, label="tercile subset")
ax[1].legend(frameon=False, fontsize=7, loc="lower left")
out = ROOT / "paper" / "figures" / "fig_ledger"
fig.savefig(f"{out}.pdf")
fig.savefig(f"{out}.png", dpi=200)
print("wrote", out)

# Appendix B: the former panel (a), per-bin gain as a fraction of the dev oracle margin
fig, ax = plt.subplots(1, 1, figsize=(3.3, 2.3), constrained_layout=True)
ax = [ax]
# per-bin curves
for (m, w), c, lab, sty in ((("videomae-base-short", "m2"), BLUE, "VideoMAE-B K400-800", "-o"),
                            (("vjepa2-vitl", "m2"), AQUA, "V-JEPA 2-L", "--s")):
    d = pb[(pb.model == m) & (pb.window == w) & (pb.cls == "all") & pb.reportable & pb.margin.notna()]
    orc = float(rows[(rows.model == m) & (rows.window == w)].oracle_margin_dev.iloc[0])
    ax[0].fill_between(d.bin, d.margin_lo / orc, d.margin_hi / orc, color=c, alpha=0.18, lw=0)
    ax[0].plot(d.bin, d.margin / orc, sty, color=c, lw=1.6, ms=3, label=lab)
ax[0].axhline(0, color="#bbb", lw=0.6)
ax[0].axhline(1, color=GREY, lw=0.8, ls="--")
ax[0].text(0.21, 0.93, "dev oracle (instrument range)", color=GREY, fontsize=7, va="top")
ax[0].set_xscale("log")
ax[0].set_xticks([0.2, 0.4, 0.8, 1.6], ["0.2", "0.4", "0.8", "1.6"])
ax[0].minorticks_off()
ax[0].set(xlabel="hidden duration $\\Delta$ (s), window m2", ylabel="margin gain / dev oracle margin",
          ylim=(-0.45, 1.05))
ax[0].legend(frameon=False, fontsize=7, loc="center right")

out = ROOT / "paper" / "figures" / "fig_perbin"
fig.savefig(f"{out}.pdf")
fig.savefig(f"{out}.png", dpi=200)
print("wrote", out)
