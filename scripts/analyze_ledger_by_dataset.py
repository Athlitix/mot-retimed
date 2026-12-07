#!/usr/bin/env python
"""Camera-ready (exploratory, requested in review): the test-split ledger statistics of analyze_ledger.py
split by dataset (SportsMOT gaps are mostly exits, DanceTrack gaps mostly occlusions). Same estimators as the
pooled rows: G(0) = mean gain in the row's two shortest reportable bins (bins fixed from the pooled row),
pooled margin, s.e., detectable effect 2.8 s.e.; the reference scale is the row's pooled dev oracle margin.
Not pre-registered. Writes docs/results/E8/rows_by_dataset.csv."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from permahorizon.law.stats import boot, load_rows, reportable, usable

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "results" / "E8"
B = 10000
pooled = pd.read_csv(OUT / "rows.csv")
R = []
for _, p in pooled.iterrows():
    raw = load_rows(p.model, p.window, "test")
    u = usable(raw[reportable(raw)])
    d = u.assign(gain=u.s_full - u.s_abl)
    rb = np.array(sorted(d.bin.unique()))
    assert len(d) == p.n, (p.model, p.window, len(d), p.n)
    for ds, s in d.groupby("dataset"):
        g0 = s[s.bin.isin(rb[:2])].gain.values
        e, lo, hi = boot(g0, np.mean, B) if len(g0) else (np.nan, np.nan, np.nan)
        se = float(s.gain.std(ddof=1) / np.sqrt(len(s))) if len(s) > 1 else np.nan
        o = p.oracle_margin_dev
        ok = o == o and o > 0
        R.append({"model": p.model, "window": p.window, "label": p.label, "dataset": ds, "n": len(s),
                  "n_exit": int((s.cls == "oov").sum()),
                  "n_G0": len(g0), "G0": e, "G0_lo": lo, "G0_hi": hi, "pooled_margin": float(s.gain.mean()), "se": se,
                  "pooled_z": float(s.gain.mean() / se) if se and se > 0 else np.nan,
                  "pooled_margin/oracle": s.gain.mean() / o if ok else np.nan,
                  "pooled_hi95/oracle": (s.gain.mean() + 1.96 * se) / o if ok else np.nan,
                  "MDE_2.8se/oracle": 2.8 * se / o if ok else np.nan})
t = pd.DataFrame(R)
t.to_csv(OUT / "rows_by_dataset.csv", index=False)
v = t[~t.model.str.startswith("dinov2")]
pd.set_option("display.width", 250)
print(v.assign(**{c: (v[c] * 1e3).round(2) for c in ("G0", "G0_lo", "G0_hi", "pooled_margin")}).round(3).to_string(index=False))
for ds, s in v.groupby("dataset"):
    print(ds, "rows", len(s), "G0_lo>0:", int((s.G0_lo > 0).sum()), "G0_hi<0:", int((s.G0_hi < 0).sum()),
          "MDE/oracle range", s["MDE_2.8se/oracle"].min().round(3), s["MDE_2.8se/oracle"].max().round(3))

# ---- appendix table: one line per (model, window), DanceTrack | SportsMOT
NAME = {"videomae-base-short": "VideoMAE-B (K400, 800 ep)", "videomae-base": "VideoMAE-B (K400, 1600 ep)",
        "videomae-large": "VideoMAE-L (K400, 1600 ep)", "videomae-base-short-ssv2": "VideoMAE-B (SSv2, 800 ep)",
        "videomae-base-ssv2": "VideoMAE-B (SSv2, 2400 ep)", "vjepa-vitl16": "V-JEPA-L (VideoMix2M)",
        "vjepa2-vitl": "V-JEPA 2-L (VideoMix22M)", "vjepa2-vith": "V-JEPA 2-H (VideoMix22M)",
        "vjepa2-vitg": "V-JEPA 2-g (VideoMix22M)"}
LAB = {"ok": "ok", "sign-form insensitive (S-ctrl S fail)": "S-fail", "instrument-insensitive (S-ctrl fail)": "M-fail"}


def cell(r):
    s = f"{1e3 * r.G0:+.2f} [{1e3 * r.G0_lo:+.2f}, {1e3 * r.G0_hi:+.2f}]"
    s = f"\\textbf{{{s}}}" if r.G0_lo > 0 else s
    return f"{r.n} ({r.n_G0}) & {s} & {r['MDE_2.8se/oracle']:.2f}"


A = ["\\begin{tabular}{@{}lll rlr rlr@{}}", "\\toprule",
     " & & & \\multicolumn{3}{c}{DanceTrack (occlusions)} & \\multicolumn{3}{c}{SportsMOT (exits)} \\\\",
     "\\cmidrule(lr){4-6}\\cmidrule(l){7-9}",
     "Model & Win. & Label & $n$ ($n_{G(0)}$) & $G(0)\\times10^3$ [95\\% CI] & MDE/orc. & $n$ ($n_{G(0)}$) & $G(0)\\times10^3$ [95\\% CI] & MDE/orc. \\\\",
     "\\midrule"]
for (m, w), s in v.groupby(["model", "window"], sort=False):
    s = s.set_index("dataset")
    A.append(f"{NAME[m]} & {w} & {LAB[s.label.iloc[0]]} & {cell(s.loc['dancetrack'])} & {cell(s.loc['sportsmot'])} \\\\")
A += ["\\bottomrule", "\\end{tabular}"]
(ROOT / "paper" / "tables" / "rows_by_dataset.tex").write_text("\n".join(A) + "\n")
tot = v.groupby(["model", "window"]).n.transform("sum")
dt = v[v.dataset == "dancetrack"]
print("DanceTrack share of row n:", (dt.n / tot[dt.index]).min().round(3), (dt.n / tot[dt.index]).max().round(3))
for ds, s in v.groupby("dataset"):
    print(ds, "n", s.n.min(), s.n.max(), "n_G0", s.n_G0.min(), s.n_G0.max(), "exit share", (s.n_exit / s.n).min().round(3), (s.n_exit / s.n).max().round(3))
