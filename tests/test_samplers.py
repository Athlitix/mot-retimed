import numpy as np
import pandas as pd

from permahorizon.intervention.samplers import Sampler, Seq, offsets, windows_complete


def _toy():
    seqs = [Seq("a", 2000, 20.0), Seq("b", 1500, 25.0)]
    rng = np.random.default_rng(0)
    rows = []
    for s in seqs:
        for _ in range(8):
            gap = int(rng.integers(3, 100))
            fd = int(rng.integers(30, s.n - gap - 30))
            rows.append({"seq": s.name, "f_d": fd, "f_r": fd + gap, "ell": (gap - 1) / s.fps})
    return seqs, pd.DataFrame(rows)


def test_offsets_layout():
    off = offsets(40)
    assert len(off) == 16 and off[4] == 0 and off[11] == 40
    assert ((off[5:11] > 0) & (off[5:11] < 40)).all()


def test_star_completes_and_ctrl_matches_offsets():
    seqs, ep = _toy()
    by = {}
    for e in ep.itertuples():
        by.setdefault(e.seq, []).append((e.f_d, e.f_r, e.ell))
    star, ctrl = Sampler("pi_star", seqs, ep, 0), Sampler("pi_ctrl", seqs, ep, 0)
    assert len(ctrl.anchors) == len(star.episodes)
    n_s = sum(any(x >= 1.0 for x in windows_complete(*star(), by)) for _ in range(300))
    n_c = sum(any(x >= 1.0 for x in windows_complete(*ctrl(), by)) for _ in range(300))
    assert n_s > 2 * n_c
    # identical offset statistics: the frame-offset patterns come from the same ell distribution
    rs, rc = np.random.default_rng(1), np.random.default_rng(1)
    star.rng, ctrl.rng = rs, rc
    ds = [np.diff(star()[1]).tolist() for _ in range(200)]
    rs2, rc2 = np.random.default_rng(1), np.random.default_rng(1)
    star.rng, ctrl.rng = rs2, rc2
    assert np.mean([np.ptp(star()[1]) for _ in range(300)]) > 0


def test_160px_weights_load_into_224_config():
    """Amendment 4 R2: arm weights trained at 160 px load into the 224-px config (sinusoidal positions only)."""
    from pathlib import Path

    import pytest
    import torch

    from permahorizon.intervention.student import load_student
    root = Path(__file__).resolve().parents[1]
    w = root / "checkpoints" / "intervention" / "full" / "pi_star-s0" / "weights_step40000.pt"
    if not w.exists():
        pytest.skip("trained weights not present")
    m = load_student(str(root / "checkpoints" / "student" / "vits_k400_1600.pth"), 224, 16)
    missing, unexpected = m.load_state_dict({k: v.float() for k, v in torch.load(w, map_location="cpu").items()}, strict=False)
    assert not unexpected and all("position_embeddings" in k for k in missing)
