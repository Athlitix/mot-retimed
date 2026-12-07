#!/usr/bin/env python
"""E1 episode census: GT gaps -> episode tables (data/derived/episodes/<dataset>_<split>.parquet).

Uses the re-timed time base from E2 (data/derived/timebase/<dataset>_<split>.parquet) when it
exists, else the nominal one (recorded in the `time_base` column)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from permahorizon.census.episodes import BIN_CENTRES, delta_bin, extract_episodes, to_frame
from permahorizon.census.gt_io import list_sequences, read_gt
from permahorizon.utils.provenance import write_provenance

ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "data" / "derived"


def load_cmc(dataset: str, split: str, seq: str) -> dict | None:
    for p in (ROOT / "data" / "cmc_cache" / f"{dataset}_{split}" / f"{seq}.npy",
              DERIVED / "cmc" / f"{dataset}_{split}" / f"{seq}.npy"):
        if p.exists():
            return np.load(p, allow_pickle=True).item()
    return None


def load_ts(dataset: str, split: str) -> dict[str, np.ndarray]:
    p = DERIVED / "timebase" / f"{dataset}_{split}.parquet"
    if not p.exists():
        return {}
    df = pd.read_parquet(p)
    out = {}
    for seq, g in df.groupby("seq"):
        g = g.sort_values("frame")
        ts = np.full(int(g.frame.max()) + 2, np.nan)
        ts[g.frame.values] = g.ts.values
        ts[-1] = ts[-2] + (ts[-2] - ts[-3])
        out[seq] = ts
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="dancetrack:val,dancetrack:train,sportsmot:val,sportsmot:train")
    ap.add_argument("--out", default=str(DERIVED / "episodes"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    card = {}
    for item in a.sets.split(","):
        ds, sp = item.split(":")
        tsmap = load_ts(ds, sp)
        eps, missing_cmc = [], []
        for s in list_sequences(ds, sp):
            cmc = load_cmc(ds, sp, s.name)
            if cmc is None:
                missing_cmc.append(s.name)
            ts = tsmap.get(s.name)
            eps += extract_episodes(read_gt(s), s.name, ds, sp, s.width, s.height, s.fps, ts=ts,
                                    cmc=cmc, time_base="retimed" if ts is not None else "nominal")
        df = to_frame(eps)
        df["bin"] = delta_bin(df.ell.values)
        df.to_parquet(out / f"{ds}_{sp}.parquet")
        tab = pd.crosstab(df.cls, df.bin).reindex(columns=range(-1, 9), fill_value=0)
        card[f"{ds}_{sp}"] = {
            "n": len(df), "missing_cmc": missing_cmc, "time_base": sorted(df.time_base.unique()),
            "by_cls_bin": {c: dict(zip(["<0.07"] + [str(x) for x in BIN_CENTRES] + [">=18"],
                                       map(int, tab.loc[c]))) for c in tab.index},
            "gt1s": df[df.ell > 1].groupby("cls").size().to_dict(),
            "empty_candidates": int((df.visible_ids == "").sum()),
        }
        print(ds, sp, json.dumps(card[f"{ds}_{sp}"]), flush=True)
    (out / "data_card.json").write_text(json.dumps(card, indent=1))
    write_provenance(out, vars(a))


if __name__ == "__main__":
    main()
