#!/usr/bin/env python
"""E1 part 2: partition, DINOv2-B crop features, h_app, look-alike sets B_e, candidate B, and the
frozen dev/test split. Writes data/derived/episodes/readout_set.parquet + split manifest."""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from permahorizon.census.gt_io import list_sequences, read_frame, read_gt
from permahorizon.census.lookalike import DinoFeat, calibrate_T, crop, softmax_entropy
from permahorizon.census.split import dev_test_split, id_hash, partition_train
from permahorizon.readout.packs import source_frame
from permahorizon.readout.windows import GRIDS, place
from permahorizon.utils.provenance import write_provenance

ROOT = Path(__file__).resolve().parents[1]
EP = ROOT / "data" / "derived" / "episodes"
SETS = [("dancetrack", "val"), ("dancetrack", "train"), ("sportsmot", "val"), ("sportsmot", "train")]


def features(df: pd.DataFrame, dino: DinoFeat, workers: int) -> dict:
    """{(dataset, split, seq, frame, track_id): feature} for every crop the rule needs."""
    seqinfo = {(s.dataset, s.split, s.name): s for ds, sp in SETS for s in list_sequences(ds, sp)}
    feats = {}
    for key, g in df.groupby(["dataset", "split", "seq"]):
        si = seqinfo[key]
        gt = read_gt(si)
        boxes = {(int(r[0]), int(r[1])): r[2:6] for r in gt}
        need: dict[int, set[int]] = {}
        for e in g.itertuples():
            need.setdefault(e.f_d, set()).add(e.track_id)
            ids = [e.track_id] + [int(x) for x in e.visible_ids.split(",") if x]
            need.setdefault(e.f_r, set()).update(ids)
        frames = sorted(need)
        with ThreadPoolExecutor(workers) as ex:
            imgs = dict(zip(frames, ex.map(lambda f: read_frame(si, f), frames)))
        keys, crops = [], []
        for f in frames:
            for tid in sorted(need[f]):
                keys.append((*key, f, tid))
                crops.append(crop(imgs[f], boxes[(f, tid)]))
        for k, v in zip(keys, dino(np.stack(crops))):
            feats[k] = v
    return feats


def sims_for(e, feats) -> tuple[np.ndarray, list[int]]:
    key = (e.dataset, e.split, e.seq)
    q = feats[(*key, e.f_d, e.track_id)]
    cands = [e.track_id] + [int(x) for x in e.visible_ids.split(",") if x]
    return np.array([float(q @ feats[(*key, e.f_r, c)]) for c in cands]), cands


def has_source(df: pd.DataFrame) -> pd.Series:
    """Model-independent exclusion rule (readout/packs.py): an out-of-window crop source frame f*
    must exist. Computed from GT boxes and the re-timed clock only."""
    seqinfo = {(s.dataset, s.split, s.name): s for ds, sp in SETS for s in list_sequences(ds, sp)}
    out = {}
    for key, g in df.groupby(["dataset", "split", "seq"]):
        si = seqinfo[key]
        tb = pd.read_parquet(ROOT / "data" / "derived" / "timebase" / f"{key[0]}_{key[1]}.parquet")
        tb = tb[tb.seq == key[2]]
        ts = np.full(si.length + 1, np.nan)
        ts[tb.frame.values] = tb.ts.values
        boxes = {(int(r[0]), int(r[1])): r[2:6].astype(float) for r in read_gt(si)}
        for e in g.itertuples():
            t_r = ts[e.f_r]
            spans = [t_r + place(G, t_r, ts[1], ts[si.length])[[0, -1]] * G.dt for G in GRIDS.values()]
            out[e.Index] = source_frame(e, boxes, ts, si.length, min(x[0] for x in spans),
                                        max(x[1] for x in spans)) is not None
    return pd.Series(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-dev-dancetrack", type=int, default=200)
    ap.add_argument("--n-dev-sportsmot", type=int, default=100)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    df = pd.concat([pd.read_parquet(EP / f"{ds}_{sp}.parquet") for ds, sp in SETS], ignore_index=True)
    part = {}
    for ds in ("dancetrack", "sportsmot"):
        part.update({(ds, s): r for s, r in partition_train(
            [x.name for x in list_sequences(ds, "train")], ds, a.seed).items()})
    df["partition"] = [("val" if e.split == "val" else part[(e.dataset, e.seq)]) for e in df.itertuples()]
    dino = DinoFeat()
    feats = features(df, dino, a.workers)
    sims = [sims_for(e, feats) for e in df.itertuples()]
    cal = [s for (s, _), e in zip(sims, df.itertuples()) if e.partition == "pool" and e.ell < 0.2 and len(s) > 1]
    T, ece = calibrate_T(cal)
    print(f"T={T:.4f} ECE={ece:.4f} on {len(cal)} pool episodes with ell<0.2 s", flush=True)
    h, pA, top1, cand_b, be, nbe = [], [], [], [], [], []
    for (s, cands), e in zip(sims, df.itertuples()):
        p, ent = softmax_entropy(s, T)
        h.append(ent)
        pA.append(float(p[0]))
        top1.append(bool(p.argmax() == 0))
        others = sorted(range(1, len(cands)), key=lambda i: -p[i])
        top3 = [cands[i] for i in others[:3]]
        near = [int(x) for x in e.near_ids.split(",") if x]
        B = sorted(set(near) | set(top3))
        be.append(",".join(map(str, B)))
        nbe.append(len(B))
        cand_b.append(max(B, key=lambda c: p[cands.index(c)]) if B else -1)
    df["h_app"], df["p_A"], df["dino_top1"] = h, pA, top1
    df["B_e"], df["n_B_e"], df["cand_B"] = be, nbe, cand_b
    ro = df[df.partition.isin(["val", "held"]) & (df.n_B_e > 0) & (df.bin >= 0) & (df.bin <= 7)].copy()
    ro["has_source"] = has_source(ro)
    n_nosrc = int((~ro.has_source).sum())
    ro = ro[ro.has_source].copy()
    ro["role"] = dev_test_split(ro, {"dancetrack": a.n_dev_dancetrack, "sportsmot": a.n_dev_sportsmot}, a.seed)
    q = ro.h_app.quantile([1 / 3, 2 / 3]).values  # terciles on the read-out set (model-independent)
    ro["h_tercile"] = np.digitize(ro.h_app, q)
    df.to_parquet(EP / "all_with_lookalike.parquet")
    ro.to_parquet(EP / "readout_set.parquet")
    test_ids = ro[ro.role == "test"].episode_id.tolist()
    dev_ids = ro[ro.role == "dev"].episode_id.tolist()
    manifest = {"T": T, "ece": ece, "n_cal": len(cal), "h_tercile_edges": q.tolist(),
                "partition": {f"{d}/{s}": r for (d, s), r in sorted(part.items())},
                "n_readout": len(ro), "n_dev": len(dev_ids), "n_test": len(test_ids),
                "test_id_sha256": id_hash(test_ids), "dev_id_sha256": id_hash(dev_ids),
                "excluded_empty_B_e": int(((df.partition != "pool") & (df.n_B_e == 0)).sum()),
                "excluded_no_source_frame": n_nosrc,
                "counts": ro.groupby(["role", "dataset", "cls", "bin"]).size().rename("n").reset_index().to_dict("records")}
    (EP / "split_manifest.json").write_text(json.dumps(manifest, indent=1))
    (EP / "test_ids.txt").write_text("\n".join(sorted(test_ids)) + "\n")
    (EP / "dev_ids.txt").write_text("\n".join(sorted(dev_ids)) + "\n")
    write_provenance(EP, vars(a), name="provenance_lookalike.json")
    print(json.dumps({k: manifest[k] for k in ("T", "ece", "n_readout", "n_dev", "n_test", "test_id_sha256")}))


if __name__ == "__main__":
    main()
