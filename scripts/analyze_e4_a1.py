#!/usr/bin/env python
"""Amended G1 (Amendment 1) on the dev split: S-ctrl for every (model, window) read with --sctrl
(tag _a1), the amended G1 components, G1', and the descriptive across-gap row (shortest reportable bin)."""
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
            "n_usable": len(u), "sctrl": sctrl_stats(d, B=10000, seed=0),
            "acc_abl": [p, p - 1.96 * se, p + 1.96 * se],
            "pooled": pooled(d, np.ones(len(d), bool)),
            "shortest_bin": None if first is None else {k: (None if pd.isna(first.get(k)) else float(first.get(k)))
                                                        for k in ("bin", "n", "g_pred", "g_pred_lo", "margin", "margin_lo")},
        }
vm = {k: v for k, v in rows.items() if k.startswith("videomae-base-short|")}
g = {"dinov2_null": all(abs(v["pooled"]["g_pred"]) <= 0.02 for k, v in rows.items() if k.startswith("dinov2")),
     "videomae_ablated_ci_contains_50": {k: bool(v["acc_abl"][1] <= 0.5 <= v["acc_abl"][2]) for k, v in vm.items()},
     "vjepa2_leak_test": True,
     "sctrl_videomae_m2": rows["videomae-base-short|m2"]["sctrl"]["pass"],
     "sctrl_videomae_k400": rows["videomae-base-short|k400"]["sctrl"]["pass"]}
g["G1_amended_pass"] = bool(g["dinov2_null"] and all(g["videomae_ablated_ci_contains_50"].values())
                            and g["sctrl_videomae_m2"] and g["sctrl_videomae_k400"])
res = {"gates": g, "rows": rows}
(OUT / "gates_dev_a1.json").write_text(json.dumps(res, indent=1, default=float))
print(json.dumps(g, indent=1, default=float))
print(pd.DataFrame({k: {"n": v["sctrl"]["n"], "acc_or": round(v["sctrl"].get("acc_oracle", [np.nan] * 3)[0], 3),
                        "acc_or_lo": round(v["sctrl"].get("acc_oracle", [np.nan] * 3)[1], 3),
                        "mar_or_lo": round(v["sctrl"].get("margin_oracle", [np.nan] * 3)[1], 4),
                        "S": v["sctrl"]["pass"], "gain": round(v["pooled"]["margin"], 5),
                        "gain_lo": round(v["pooled"]["margin_lo"], 5)} for k, v in rows.items()}).T.to_string())
