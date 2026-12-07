#!/usr/bin/env python
"""Section 2 tracker table (E14): SportsMOT val, drop-affected sequences, predict-only re-timing (E14-A1) for all
five trackers; mark the confirmatory plan cells. Writes paper/tables/e14.tex and paper/tables/e14_full.tex."""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
E = ROOT / "docs" / "results" / "E14"
plan, kf = pd.read_csv(E / "cells.csv"), pd.read_csv(E / "cells_kf.csv")
NAME = {"sort": "SORT", "bytetrack": "ByteTrack", "ocsort": "OC-SORT", "botsort": "BoT-SORT$^\\star$",
        "arcsort": "ARC-SORT$^\\star$"}
# Review build: one pre-registered tracker is omitted for anonymity (restored with --camera-ready). Its cells stay
# in the analysis, so the claim marks and Holm-adjusted p-values are those of the full pre-registered 10-cell family.
if "--camera-ready" not in sys.argv:
    del NAME["arcsort"]
ci = lambda r, k: f"{r[k]:+.1f} [{r[k + '_lo']:+.1f}, {r[k + '_hi']:+.1f}]"  # noqa: E731


def rows(df, ds, pop="affected"):
    return df[(df.dataset == ds) & (df.population == pop)].set_index("tracker")


k = rows(kf, "sportsmot")
p = rows(plan, "sportsmot")
L = ["\\begin{tabular}{@{}llrr@{}}", "\\toprule",
     "Tracker & $\\Delta$HOTA re-timed & vs.\\ placebo & $\\Delta$IDSW \\\\", "\\midrule"]
for t in NAME:
    r = k.loc[t]
    mark = "\\,\\checkmark" if bool(r.claim) else ""
    conf = "$^\\dagger$" if bool(p.loc[t].claim) else ""
    L.append(f"{NAME[t]}{conf} & {ci(r, 'd_rt')}{mark} & {r.d_rt_minus_pl:+.1f} & {int(r.d_rt_IDSW):+d} \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
(ROOT / "paper" / "tables" / "e14.tex").write_text("\n".join(L) + "\n")

F = ["\\begin{tabular}{@{}llrlll@{}}", "\\toprule",
     "Data & Tracker & HOTA & $\\Delta$ re-timed, empty step (plan) & $\\Delta$ re-timed, predict-only (E-A1) & $\\Delta$ vs.\\ placebo (E-A1) \\\\",
     "\\midrule"]
for ds, dn in (("sportsmot", "SportsMOT"), ("dancetrack", "DanceTrack")):
    k, p = rows(kf, ds), rows(plan, ds)
    for t in NAME:
        F.append(f"{dn} ({int(k.loc[t].n_seq)}) & {NAME[t].replace('$^\\star$', '')} & {k.loc[t].HOTA_nominal:.1f} & "
                 f"{ci(p.loc[t], 'd_rt')}{' \\checkmark' if bool(p.loc[t].claim) else ''} & "
                 f"{ci(k.loc[t], 'd_rt')}{' \\checkmark' if bool(k.loc[t].claim) else ''} & {ci(k.loc[t], 'd_rt_minus_pl')} \\\\")
F += ["\\bottomrule", "\\end{tabular}"]
(ROOT / "paper" / "tables" / "e14_full.tex").write_text("\n".join(F) + "\n")
print("\n".join(L))
