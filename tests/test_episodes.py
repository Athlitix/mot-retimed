import numpy as np

from permahorizon.census.episodes import BIN_EDGES, delta_bin, extract_episodes


def _track(tid, frames, x, y=500, w=50, h=100):
    return [[f, tid, x(f) if callable(x) else x, y, w, h] for f in frames]


def test_gap_rules_and_duration():
    rows = _track(1, list(range(1, 11)) + list(range(13, 20)), 900)   # 2 hidden frames -> episode
    rows += _track(2, list(range(1, 6)) + list(range(7, 20)), 600)    # 1 hidden frame -> excluded
    rows += _track(3, range(1, 20), 950)                              # neighbour, always visible
    eps = extract_episodes(np.array(rows, float), "s", "toy", "val", 1920, 1080, fps=20)
    assert len(eps) == 1
    e = eps[0]
    assert (e.track_id, e.f_d, e.f_r, e.n_hidden) == (1, 10, 13, 2)
    assert abs(e.ell - 0.10) < 1e-9 and e.cls == "occ"
    assert e.near_ids == "3" and e.visible_ids == "2,3"


def test_oov_needs_border_and_exit():
    # walks left off the image at 10 px/frame, comes back after 30 frames
    rows = _track(1, range(1, 8), lambda f: 70 - 10 * (f - 1)) + _track(1, range(38, 45), 5)
    eps = extract_episodes(np.array(rows, float), "s", "toy", "val", 1920, 1080, fps=20)
    assert eps[0].cls == "oov" and eps[0].border_d and eps[0].exit_fwd


def test_static_camera_border_without_exit_is_occ():
    rows = _track(1, list(range(1, 8)) + list(range(20, 30)), 60)  # standing still at the border
    eps = extract_episodes(np.array(rows, float), "s", "toy", "val", 1920, 1080, fps=20)
    assert eps[0].border_d and eps[0].cls == "occ"


def test_bins():
    assert list(delta_bin(np.array([0.1, 0.15, 1.6, 0.05, 20]))) == [0, 1, 4, -1, 8]
    assert len(BIN_EDGES) == 9


def test_reportable_rule():
    import pandas as pd

    from permahorizon.law.stats import reportable
    d = pd.DataFrame({"bin": [0, 1, 2, 3], "dt": [0.25, 0.25, 0.25, 0.125]})
    assert reportable(d).tolist() == [False, False, True, True]


def test_sctrl_paired_lift_rejects_biased_baseline():
    """Amendment 3 R2: biased baseline (acc_full_P2 = 0.65) with zero oracle effect must fail (S)."""
    import numpy as np
    import pandas as pd

    from permahorizon.law.stats import sctrl_stats
    rng = np.random.default_rng(0)
    n = 200
    s_full = np.where(rng.random(n) < 0.65, 0.01, -0.01)
    d = pd.DataFrame({"bin": 3, "dt": 0.125, "n_pre": 1, "n_P2": 4, "s_full": s_full, "s_abl": s_full,
                      "s_full_P2": s_full, "s_abl_P2": s_full, "s_oracle_P2": s_full + 1e-4})
    r = sctrl_stats(d, B=500)
    assert r["acc_oracle"][1] > 0.5          # the withdrawn criterion would have passed
    assert r["pass_M"] and not r["pass_S"]   # the paired lift does not
