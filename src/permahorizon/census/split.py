"""Sequence partition and the dev/test episode split (ARCHITECTURE §3.2; DECISIONS 2026-10-19).

Train sequences are split 50/50 per dataset into
  pool  — intervention frames (memmap), the pi* episode pool, pi_ctrl anchors, the empirical
          train hazard in the hazard family, and the h_app temperature calibration;
  held  — read-out episodes only.
The read-out set is val ∪ train-held, so no read-out episode was ever seen by the intervention
student. SportsMOT is stratified by sport (splits_txt/{basketball,football,volleyball}.txt).
The dev split (≈200 DanceTrack + ≈100 SportsMOT episodes) is drawn from the read-out set,
stratified by Δ bin × class; everything else in the read-out set is test.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from .gt_io import DATA


def sport_of() -> dict[str, str]:
    out = {}
    for sport in ("basketball", "football", "volleyball"):
        p = DATA / "SportsMOT" / "splits_txt" / f"{sport}.txt"
        if p.exists():
            for line in p.read_text().split():
                out[line.strip()] = sport
    return out


def partition_train(seqs: list[str], dataset: str, seed: int = 0) -> dict[str, str]:
    """{seq: 'pool'|'held'} with an exact half per stratum (pool gets the extra one)."""
    rng = np.random.default_rng(seed)
    strata: dict[str, list[str]] = {}
    sp = sport_of() if dataset == "sportsmot" else {}
    for s in sorted(seqs):
        strata.setdefault(sp.get(s, "all"), []).append(s)
    out = {}
    for _, ss in sorted(strata.items()):
        perm = rng.permutation(len(ss))
        k = (len(ss) + 1) // 2
        for i, j in enumerate(perm):
            out[ss[j]] = "pool" if i < k else "held"
    return out


def dev_test_split(df: pd.DataFrame, n_dev: dict[str, int], seed: int = 0) -> pd.Series:
    """Per dataset, draw n_dev episodes stratified proportionally by (cls, bin). Returns a Series
    of 'dev'/'test' aligned with df."""
    rng = np.random.default_rng(seed)
    role = pd.Series("test", index=df.index)
    for ds, n in n_dev.items():
        sub = df[df.dataset == ds]
        groups = sub.groupby(["cls", "bin"]).groups
        total = len(sub)
        alloc = {g: n * len(ix) / total for g, ix in groups.items()}
        take = {g: int(np.floor(v)) for g, v in alloc.items()}
        # largest remainders until n is reached
        for g in sorted(alloc, key=lambda g: alloc[g] - take[g], reverse=True)[: n - sum(take.values())]:
            take[g] += 1
        for g, ix in sorted(groups.items()):
            ix = np.array(sorted(ix))
            pick = rng.choice(ix, size=min(take[g], len(ix)), replace=False)
            role.loc[pick] = "dev"
    return role


def id_hash(ids) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()
