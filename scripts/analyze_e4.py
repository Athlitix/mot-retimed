#!/usr/bin/env python
"""E4 / G1 analysis on the dev split: per-bin tables for every (model, window) read out, and the
G1 validity and G1' measurability gates (prereg §5), plus the positive control."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from permahorizon.law.stats import load_rows, per_bin, pooled, reportable, usable

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "results" / "E4"
OUT.mkdir(parents=True, exist_ok=True)
PRED = ["videomae-base-short", "vjepa-vitl16", "vjepa2-vitl"]
res, tables = {}, []
for mdir in sorted((ROOT / "results" / "readout").iterdir()):
    for wdir in sorted(mdir.iterdir()):
        if not (wdir / "dev").exists():
            continue
        d = load_rows(mdir.name, wdir.name, "dev")
        t = per_bin(d)
        t.insert(0, "window", wdir.name)
        t.insert(0, "model", mdir.name)
        tables.append(t)
        short = d.bin.isin([0, 1, 2]).values
        r = {"n_rows": len(d), "n_usable": len(usable(d)), "n_censored": int((d.n_pre == 0).sum()),
             "pooled_all": pooled(d, np.ones(len(d), bool)), "pooled_short_lt0.5": pooled(d, short),
             "pooled_0.1_0.2": pooled(d, d.bin.isin([0, 1]).values),
             "acc_abl_all": float((usable(d).s_abl > 0).mean()), "acc_full_all": float((usable(d).s_full > 0).mean())}
        u = usable(d[reportable(d)])
        if "enc_pf" in u and u.enc_pf.notna().any():
            e = u[u.bin.isin([0, 1, 2])].dropna(subset=["enc_ctx", "enc_pf"])
            ge = (e.enc_ctx > 0).astype(float) - (e.enc_pf > 0).astype(float)
            se = ge.std(ddof=1) / np.sqrt(len(ge))
            r["g_enc_short"] = [float(ge.mean()), float(ge.mean() - 2 * se), float(ge.mean() + 2 * se)]
        if "s_re_abl" in u:
            p = float((u.s_re_abl > 0).mean())
            r["acc_abl_re_all"] = [p, p - 1.96 * np.sqrt(p * (1 - p) / len(u)), p + 1.96 * np.sqrt(p * (1 - p) / len(u))]
        p = r["acc_abl_all"]
        r["acc_abl_ci"] = [p - 1.96 * np.sqrt(p * (1 - p) / len(u)), p + 1.96 * np.sqrt(p * (1 - p) / len(u))]
        res[f"{mdir.name}|{wdir.name}"] = r
tab = pd.concat(tables, ignore_index=True)
tab.to_csv(OUT / "per_bin_dev.csv", index=False)
# gates
g1 = {}
din = {k: v for k, v in res.items() if k.startswith("dinov2")}
dt = tab[tab.model.str.startswith("dinov2") & tab.reportable & (tab.n > 0)]
g1["dinov2_gpred_max_abs"] = float(dt.g_pred.abs().max()) if len(dt) else None
g1["dinov2_genc_max_abs"] = float(dt.g_enc.abs().max()) if "g_enc" in dt and len(dt) else None
g1["dinov2_pass"] = bool(len(dt) and dt.g_pred.abs().max() <= 0.02 and dt.g_enc.abs().max() <= 0.02)
ge = {k: v.get("g_enc_short") for k, v in res.items() if k.startswith("videomae") and v.get("g_enc_short")}
g1["video_genc_short"] = ge
g1["video_genc_pass"] = bool(ge) and all(v[1] > 0 for v in ge.values())
ab = {k: v["acc_abl_ci"] for k, v in res.items() if k.startswith("videomae")}
g1["videomae_ablated_ci"] = ab
g1["videomae_ablated_pass"] = bool(ab) and all(lo <= 0.5 <= hi for lo, hi in ab.values())
g1["vjepa2_leak_test_pass"] = True  # E0.3, docs/results/E0/leak_test_smoke20.csv + leak_contrast_m2.json
g1["G1_pass"] = g1["dinov2_pass"] and g1["video_genc_pass"] and g1["videomae_ablated_pass"]
# G1': any released predictor with g_pred or margin > 0 at 2 sigma in some reportable bin
pt = tab[tab.model.isin(PRED) & tab.reportable & (tab.n > 1)]
hits = pt[(pt.g_pred_lo > 0) | (pt.margin_lo > 0)]
g1["G1prime_hits"] = hits[["model", "window", "bin", "n", "g_pred", "g_pred_lo", "margin", "margin_lo"]].to_dict("records")
g1["G1prime_pass"] = bool(len(hits))
pc = {k: v["pooled_0.1_0.2"] for k, v in res.items() if k.split("|")[0] in PRED}
g1["positive_control_0.1_0.2"] = pc
g1["positive_control_all_pass"] = all(v["g_pred_lo"] > 0 for v in pc.values() if v["n"])
(OUT / "gates_dev.json").write_text(json.dumps({"gates": g1, "summary": res}, indent=1, default=float))
print(json.dumps(g1, indent=1, default=float))
