#!/usr/bin/env python
"""Build episode packs (readout/packs.py) for the read-out set: data/derived/packs/<grid>/<key>.npz,
key = sha1(episode_id)[:16]. Idempotent; parallel over sequences."""
from __future__ import annotations

import argparse
import hashlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from permahorizon.census.gt_io import frame_bytes, list_sequences, read_gt
from permahorizon.readout.packs import build_pack, save_pack
from permahorizon.utils.provenance import write_provenance

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "derived" / "packs"


def key(eid: str) -> str:
    return hashlib.sha1(eid.encode()).hexdigest()[:16]


def load_ts(ds, sp):
    tb = pd.read_parquet(ROOT / "data" / "derived" / "timebase" / f"{ds}_{sp}.parquet")
    out = {}
    for seq, g in tb.groupby("seq"):
        ts = np.full(int(g.frame.max()) + 1, np.nan)
        ts[g.frame.values] = g.ts.values
        out[seq] = ts
    return out


def one(args):
    (ds, sp, seq), eps, grids = args
    si = [s for s in list_sequences(ds, sp) if s.name == seq][0]
    ts = load_ts(ds, sp)[seq]
    gt = read_gt(si)
    boxes = {(int(r[0]), int(r[1])): r[2:6].astype(float) for r in gt}
    n = 0
    for e in eps.itertuples():
        for g in grids:
            p = OUT / g / f"{key(e.episode_id)}.npz"
            if p.exists():
                continue
            save_pack(p, build_pack(e, g, ts, boxes, lambda f: frame_bytes(si, f), si.length))
            n += 1
    return seq, n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--roles", default="dev,test")
    ap.add_argument("--grids", default="g0125,g0133,g0167,g0250x64")
    ap.add_argument("--ids", help="optional file with episode ids to restrict to")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    ro = pd.read_parquet(ROOT / "data" / "derived" / "episodes" / "readout_set.parquet")
    ro = ro[ro.role.isin(a.roles.split(","))]
    if a.ids:
        ro = ro[ro.episode_id.isin(Path(a.ids).read_text().split())]
    grids = a.grids.split(",")
    jobs = [(k, g, grids) for k, g in ro.groupby(["dataset", "split", "seq"])]
    with Pool(a.workers) as p:
        tot = 0
        for seq, n in p.imap_unordered(one, jobs):
            tot += n
    print(f"built {tot} packs for {len(ro)} episodes x {len(grids)} grids")
    write_provenance(OUT, vars(a), name=f"provenance_{a.roles.replace(',', '_')}.json")


if __name__ == "__main__":
    main()
