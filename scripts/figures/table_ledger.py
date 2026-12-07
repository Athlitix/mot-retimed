#!/usr/bin/env python
"""Table 1 (frozen numbers): per-model identity ledger from docs/results/E8/rows.csv and the frozen predictions.
Writes paper/tables/ledger.tex (booktabs). G(0) = mean margin gain s_full - s_abl over the two shortest reportable bins (×10^3, 95 % CI);
pooled = pooled margin gain over reportable bins as a fraction of the row's dev S-ctrl oracle margin
(point and 95 % upper bound). Label marks: † sign-form insensitive (S-ctrl (S) fail), ‡ instrument-insensitive."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
rows = pd.read_csv(ROOT / "docs" / "results" / "E8" / "rows.csv")
pred = json.loads((ROOT / "prereg" / "predictions_v1.json").read_text())["horizon_median_range_k-1"]
MODELS = [("videomae-base-short", "VideoMAE-B", "K400, 800 ep", "k400"),
          ("videomae-base", "VideoMAE-B", "K400, 1600 ep", "k400"),
          ("videomae-large", "VideoMAE-L", "K400, 1600 ep", "k400"),
          ("videomae-base-short-ssv2", "VideoMAE-B", "SSv2, 800 ep", "ssv2"),
          ("videomae-base-ssv2", "VideoMAE-B", "SSv2, 2400 ep", "ssv2"),
          ("vjepa-vitl16", "V-JEPA-L", "VideoMix2M", "k400"),
          ("vjepa2-vitl", "V-JEPA 2-L", "VideoMix22M", "vj2"),
          ("vjepa2-vith", "V-JEPA 2-H", "VideoMix22M", "vj2"),
          ("vjepa2-vitg", "V-JEPA 2-g", "VideoMix22M", "vj2")]
MARK = {"ok": "", "sign-form insensitive (S-ctrl S fail)": "$^\\dagger$", "instrument-insensitive (S-ctrl fail)": "$^\\ddagger$"}


def g0(r):
    s = f"{1e3 * r.G0:+.2f} [{1e3 * r.G0_lo:+.2f}, {1e3 * r.G0_hi:+.2f}]{MARK.get(r.label, '')}"
    return f"\\textbf{{{s}}}" if r.G0_lo > 0 else s


lines = ["\\begin{tabular}{@{}ll l l r r@{}}", "\\toprule",
         "Model & Recipe & $G(0)\\times10^3$, native & $G(0)\\times10^3$, m2 & m2 gain / oracle & Pred.\\ (s) \\\\", "\\midrule"]
for m, name, rec, nat in MODELS:
    rn = rows[(rows.model == m) & (rows.window == nat)].iloc[0]
    r2 = rows[(rows.model == m) & (rows.window == "m2")].iloc[0]
    frac = f"{r2['pooled_margin/oracle']:+.2f} ({r2['pooled_hi95/oracle']:.2f})"
    lines.append(f"{name} & {rec} & {g0(rn)} & {g0(r2)} & {frac} & {pred[m][0]:.2f} \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
out = ROOT / "paper" / "tables" / "ledger.tex"
out.parent.mkdir(exist_ok=True)
out.write_text("\n".join(lines) + "\n")
print("\n".join(lines))

# ---- appendix: every row (Table A1)
LAB = {"ok": "ok", "sign-form insensitive (S-ctrl S fail)": "S-fail", "instrument-insensitive (S-ctrl fail)": "M-fail",
       "n/a (image model)": "n/a"}
NAME = {m: f"{n} ({r})" for m, n, r, _ in MODELS} | {"dinov2-base": "DINOv2-B (image control)"}
A = ["\\begin{tabular}{@{}llrlrrrl@{}}", "\\toprule",
     "Model & Win. & $n$ & Label & $G(0)\\times10^3$ [95\\% CI] & $z$ & MDE/orc. & Half-gain duration \\\\", "\\midrule"]
for r in rows.itertuples():
    kn = r.knee if isinstance(r.knee, str) else ""
    kn = ("not localised" if kn.startswith("not localised") else "no measurable $G(0)$" if kn.startswith("no measurable")
          else "not evaluable" if kn.startswith("not evaluable") else kn.replace(" s ", "\\,s ") + " (expl.)" if kn else "--")
    kn = "$G\\equiv0$ (control)" if r.label.startswith("n/a") else kn
    z = f"{r.pooled_z:+.2f}" if r.pooled_z == r.pooled_z else "--"
    mde = f"{r._19:.2f}" if r._19 == r._19 else "--"
    A.append(f"{NAME[r.model]} & {r.window} & {r.n} & {LAB[r.label]} & {g0(r).replace(MARK.get(r.label, ''), '')} & {z} & {mde} & {kn} \\\\")
A += ["\\bottomrule", "\\end{tabular}"]
(ROOT / "paper" / "tables" / "rows_full.tex").write_text("\n".join(A) + "\n")

# ---- appendix: intervention record (Table A2) and held loss (Table A3)
iv = json.loads((ROOT / "docs" / "results" / "E9" / "intervention_stat.json").read_text())
I = ["\\begin{tabular}{@{}lrrrl@{}}", "\\toprule",
     "Window & $n$ & $T\\times10^3$ & 97.5\\% l.b. & per seed ($\\times10^3$) \\\\", "\\midrule"]
for w in ("m4", "m2", "m8"):
    x = iv["windows"][w]
    I.append(f"{w} & {x['n']} & {1e3 * x['T']:+.2f} & {1e3 * x['lower_97_5']:+.2f} & "
             + ", ".join(f"{1e3 * v:+.2f}" for v in x["per_seed"]) + " \\\\")
I += ["\\bottomrule", "\\end{tabular}"]
(ROOT / "paper" / "tables" / "intervention.tex").write_text("\n".join(I) + "\n")
hl = pd.DataFrame(json.loads((ROOT / "docs" / "results" / "E9" / "held_loss.json").read_text())["rows"])
hl["arm"] = hl.model.str.replace(r"-s\d$", "", regex=True)
g = hl.groupby(["arm", "size"]).held_loss.agg(["min", "max"]).reset_index()
H = ["\\begin{tabular}{@{}lcc@{}}", "\\toprule", "Checkpoint & 160\\,px & 224\\,px \\\\", "\\midrule"]
for arm, lab in (("step0", "step 0 (pre-trained at 224\\,px)"), ("pi_star", "$\\pi^*$, 40k (3 seeds)"),
                 ("pi_ctrl", "$\\pi_{\\text{ctrl}}$, 40k (3 seeds)"), ("pi_a", "$\\pi_a$, 40k (3 seeds)")):
    c = [g[(g.arm == arm) & (g["size"] == s)].iloc[0] for s in (160, 224)]
    H.append(f"{lab} & " + " & ".join(f"{x['min']:.3f}" if arm == "step0" else f"{x['min']:.3f}--{x['max']:.3f}" for x in c) + " \\\\")
H += ["\\bottomrule", "\\end{tabular}"]
(ROOT / "paper" / "tables" / "heldloss.tex").write_text("\n".join(H) + "\n")
print("appendix tables written")
