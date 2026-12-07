#!/usr/bin/env python
"""E14 analysis exactly as prereg/PLAN_E14_2026-10-21.md: TrackEval per sequence, then paired sequence bootstrap
of Δ_rt = retimed − nominal, Δ_pl = placebo − nominal and Δ_rt−pl on the affected sequences (primary) and on all
sequences (secondary), Holm across the 10 tracker × dataset cells on the Δ_rt−pl bootstrap p-values.

    ARC=../../ARC-SORT; PYTHONPATH=$ARC $ARC/arcsort-env/bin/python scripts/e14_analyze.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ARC = (ROOT / ".." / ".." / "ARC-SORT").resolve()
sys.path.insert(0, str(ARC))
from tools.compare_report import run_evaluation_capture  # noqa: E402

GT = {"sportsmot": ARC / "data/SportsMOT/val", "dancetrack": ARC / "data/DanceTrack/val"}
TB = {"sportsmot": "sportsmot_val", "dancetrack": "dancetrack_val"}
TRACKERS = ["sort", "bytetrack", "ocsort", "botsort", "arcsort"]
CONDS = ["nominal", "retimed", "placebo"]
B = 10000
OUT = ROOT / "docs" / "results" / "E14"


def affected(ds: str) -> set[str]:
    tb = pd.read_csv(ROOT / "data" / "derived" / "timebase" / f"{TB[ds]}.csv")
    s = set()
    for q, g in tb.groupby("seq"):
        dt = np.diff(g.sort_values("frame").ts.values)
        if len(dt) and (dt >= 1.5 * dt.min()).any() and not q.startswith("v_i2_L4qquVg0"):
            s.add(q)
    return s


def per_seq(ds: str, cond: str, tracker: str) -> pd.DataFrame:
    res = run_evaluation_capture(GT[ds], ROOT / "results" / "E14" / ds / cond, tracker, num_cores=8)
    rows = []
    for seq, r in res.items():
        if seq == "COMBINED_SEQ":
            continue
        p = r["pedestrian"]
        rows.append({"dataset": ds, "cond": cond, "tracker": tracker, "seq": seq,
                     "HOTA": float(np.mean(p["HOTA"]["HOTA"])) * 100, "AssA": float(np.mean(p["HOTA"]["AssA"])) * 100,
                     "DetA": float(np.mean(p["HOTA"]["DetA"])) * 100, "IDF1": float(p["Identity"]["IDF1"]) * 100,
                     "IDSW": int(p["CLEAR"]["IDSW"])})
    return pd.DataFrame(rows)


def boot(d: np.ndarray, seed: int = 0) -> tuple[float, float, float, float]:
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    p = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), float(min(p, 1.0))


ap = argparse.ArgumentParser()
ap.add_argument("--suffix", default="", help="'' = plan conditions; '_kf' = E14-A1 predict-only (exploratory)")
SFX = ap.parse_args().suffix
OUT.mkdir(parents=True, exist_ok=True)
cache = OUT / "per_seq.csv"
df = pd.read_csv(cache) if cache.exists() else pd.DataFrame(columns=["dataset", "cond", "tracker"])
want = [(ds, c, t) for ds in GT for c in ("nominal", "retimed" + SFX, "placebo" + SFX) for t in TRACKERS]
have = set(map(tuple, df[["dataset", "cond", "tracker"]].drop_duplicates().values.tolist()))
new = [per_seq(*w) for w in want if w not in have]
if new:
    df = pd.concat([df] + new, ignore_index=True)
    df.to_csv(cache, index=False)
df = df[df.cond.isin(["nominal", "retimed" + SFX, "placebo" + SFX])].replace({"cond": {"retimed" + SFX: "retimed", "placebo" + SFX: "placebo"}})

cells = []
for ds in GT:
    aff = affected(ds)
    for t in TRACKERS:
        w = df[(df.dataset == ds) & (df.tracker == t)].pivot(index="seq", columns="cond", values="HOTA")
        for pop, idx in (("affected", w.index.isin(aff)), ("all", np.ones(len(w), bool))):
            x = w[idx]
            rt, pl = (x.retimed - x.nominal).values, (x.placebo - x.nominal).values
            c = {"dataset": ds, "tracker": t, "population": pop, "n_seq": int(idx.sum()),
                 "HOTA_nominal": float(x.nominal.mean())}
            for name, d in (("rt", rt), ("pl", pl), ("rt_minus_pl", rt - pl)):
                m, lo, hi, p = boot(d)
                c |= {f"d_{name}": m, f"d_{name}_lo": lo, f"d_{name}_hi": hi, f"p_{name}": p}
            for met in ("AssA", "DetA", "IDF1", "IDSW"):
                v = df[(df.dataset == ds) & (df.tracker == t)].pivot(index="seq", columns="cond", values=met)[idx]
                c[f"d_rt_{met}"] = float((v.retimed - v.nominal).mean()) if met != "IDSW" else int((v.retimed - v.nominal).sum())
            cells.append(c)
res = pd.DataFrame(cells)
prim = res[res.population == "affected"].copy()
order = prim.p_rt_minus_pl.sort_values().index
m = len(prim)
holm, running = {}, 0.0
for i, ix in enumerate(order):
    running = max(running, min(1.0, (m - i) * prim.loc[ix, "p_rt_minus_pl"]))
    holm[ix] = running
prim["p_holm"] = pd.Series(holm)
prim["claim"] = [bool((r.d_rt_lo > 0 or r.d_rt_hi < 0) and (r.d_rt_minus_pl_lo > 0 or r.d_rt_minus_pl_hi < 0)
                      and np.sign(r.d_rt) == np.sign(r.d_rt_minus_pl) and r.p_holm < 0.05) for r in prim.itertuples()]
res = res.merge(prim[["dataset", "tracker", "population", "p_holm", "claim"]], how="left")
res.to_csv(OUT / f"cells{SFX}.csv", index=False)
(OUT / f"summary{SFX}.json").write_text(json.dumps({
    "plan": "prereg/PLAN_E14_2026-10-21.md" + (" + AMENDMENT_E14 (exploratory)" if SFX else ""), "B": B, "n_cells": m, "n_claims": int(prim.claim.sum()),
    "affected": {ds: sorted(affected(ds)) for ds in GT}}, indent=1))
pd.set_option("display.width", 220)
print(res[["dataset", "tracker", "population", "n_seq", "HOTA_nominal", "d_rt", "d_rt_lo", "d_rt_hi", "d_pl",
           "d_rt_minus_pl", "d_rt_minus_pl_lo", "d_rt_minus_pl_hi", "p_holm", "claim", "d_rt_AssA", "d_rt_IDSW"]]
      .round(3).to_string(index=False))
