#!/usr/bin/env python
"""Per-window episode sets for the intervention statistic (prereg §6): test episodes with ℓ > 1 s that
have at least one pre-occlusion tube sample of A inside the window. GT/pack metadata only (no model)."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from permahorizon.readout.windows import WINDOWS, select

ROOT = Path(__file__).resolve().parents[1]
ro = pd.read_parquet(ROOT / "data" / "derived" / "episodes" / "readout_set.parquet")
t = ro[(ro.role == "test") & (ro.ell > 1)]
out = {}
for w in ("m2", "m4", "m8"):
    win = WINDOWS[w]
    keep = []
    for e in t.itertuples():
        z = np.load(ROOT / "data" / "derived" / "packs" / win.grid / f"{hashlib.sha1(e.episode_id.encode()).hexdigest()[:16]}.npz", allow_pickle=True)
        idx = select(win, z["js"])
        pre = (z["js"][idx] < 0) & ~np.isnan(z["a_box"][idx, 0])
        if pre.any():
            keep.append(e.episode_id)
    s = t[t.episode_id.isin(keep)]
    out[w] = {"n": len(s), "occ": int((s.cls == "occ").sum()), "oov": int((s.cls == "oov").sum()),
              "nonretimable": int(s.seq.str.startswith(("v_i2_L4qquVg0", "v_ITo3sCnpw_k")).sum()),
              "ids_sha256": hashlib.sha256("\n".join(sorted(keep)).encode()).hexdigest()}
    (ROOT / "docs" / "results" / "E1" / f"primary_set_{w}.txt").write_text("\n".join(sorted(keep)) + "\n")
print(json.dumps(out, indent=1))
(ROOT / "docs" / "results" / "E1" / "primary_sets.json").write_text(json.dumps(out, indent=1))
