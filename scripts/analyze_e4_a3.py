#!/usr/bin/env python
"""Amended G1 under Amendment 3 on the dev split (existing _a1 rows; no model re-run): S-ctrl (M) and (S)
for every (model, window), labels, the A3 G1 components (leak test read from its result files, DINOv2 null
per reportable bin), G1', and the descriptive across-gap row. Writes gates_dev_a3.json (gates_dev_a1.json kept)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from permahorizon.law.stats import load_rows, per_bin, pooled, reportable, sctrl_stats, usable

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "results" / "E4"
rows = {}
for mdir in sorted((ROOT / "results" / "readout").glob("*_a1")):
    for wdir in sorted(mdir.iterdir()):
        if not (wdir / "dev").exists():
            continue
        d = load_rows(mdir.name, wdir.name, "dev")
        u = usable(d[reportable(d)])
        t = per_bin(d)
        t = t[t.reportable & (t.n > 0)]
        first = t.iloc[0] if len(t) else None
        p = float((u.s_abl > 0).mean())
        se = np.sqrt(p * (1 - p) / len(u))
        rows[f"{mdir.name[:-3]}|{wdir.name}"] = {
            "n_usable": len(u), "sctrl": sctrl_stats(d, B=10000, seed=0, image_model=mdir.name.startswith("dinov2")),
            "acc_abl": [p, p - 1.96 * se, p + 1.96 * se],
            "pooled": pooled(d, np.ones(len(d), bool)),
            "shortest_bin": None if first is None else {k: (None if pd.isna(first.get(k)) else float(first.get(k)))
                                                        for k in ("bin", "n", "g_pred", "g_pred_lo", "margin", "margin_lo")},
        }
vm = {k: v for k, v in rows.items() if k.startswith("videomae-base-short|")}
dn = []
for w in ("m2", "m4"):
    t = per_bin(load_rows("dinov2-base_a1", w, "dev"), B=500)
    t = t[t.reportable & (t.n > 0)]
    dn.append(float(t.g_pred.abs().max()))
    dn.append(float(t.g_enc.abs().max()))
leak = pd.read_csv(ROOT / "docs" / "results" / "E0" / "leak_test_smoke20.csv")
lc = json.loads((ROOT / "docs" / "results" / "E0" / "leak_contrast_m2.json").read_text())
drop, blank = leak[leak.model == "vjepa2-vitl"], leak[leak.model == "vjepa2-vitl-blank"]
leak_pass = bool((abs(drop.margin_full.values - blank.margin_full.values) < 0.005).all()
                 and lc["leak_contrast_mean"] - 2 * lc["leak_contrast_se"] > 0)
g = {"dinov2_null": bool(max(dn) <= 0.02), "dinov2_max_abs_per_bin": max(dn),
     "videomae_ablated_ci_contains_50": {k: bool(v["acc_abl"][1] <= 0.5 <= v["acc_abl"][2]) for k, v in vm.items()},
     "vjepa2_leak_test": leak_pass,
     "sctrl_videomae_m2": rows["videomae-base-short|m2"]["sctrl"]["pass"],
     "sctrl_videomae_k400": rows["videomae-base-short|k400"]["sctrl"]["pass"]}
g["G1_amended_pass"] = bool(g["dinov2_null"] and all(g["videomae_ablated_ci_contains_50"].values())
                            and g["sctrl_videomae_m2"] and g["sctrl_videomae_k400"])
res = {"gates": g, "rows": rows}
(OUT / "gates_dev_a3.json").write_text(json.dumps(res, indent=1, default=float))
print(json.dumps(g, indent=1, default=float))
print(pd.DataFrame({k: {"n": v["sctrl"]["n"], "lift": round(v["sctrl"].get("lift_oracle", [np.nan] * 3)[0], 3),
                        "lift_lo": round(v["sctrl"].get("lift_oracle", [np.nan] * 3)[1], 3),
                        "mar_or_lo": round(v["sctrl"].get("margin_oracle", [np.nan] * 3)[1], 4),
                        "label": v["sctrl"].get("label", "n/a"), "gain": round(v["pooled"]["margin"], 5),
                        "gain_lo": round(v["pooled"]["margin_lo"], 5)} for k, v in rows.items()}).T.to_string())
