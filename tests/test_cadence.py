import numpy as np

from permahorizon.hygiene.cadence import detect, gt_accel, lag5_excess, pooled_acf, timestamps


def _diffs(n, phase, rng, amp=0.6):
    base = 5 + rng.normal(0, 0.3, n) + np.sin(np.arange(n) / 50)
    base[np.arange(n) % 5 == phase] *= 1 + amp
    return base


def test_recovers_drop_phase():
    rng = np.random.default_rng(0)
    for ph in range(5):
        r = detect(_diffs(1000, ph, rng))
        assert r["detected"] and r["phase_mode"] == ph


def test_no_drop_not_detected():
    rng = np.random.default_rng(1)
    assert not detect(5 + rng.normal(0, 0.3, 1000))["detected"]


def test_timestamps_preserve_duration():
    ts = timestamps(26, 25.0, np.full(25, 2), True)
    assert np.isclose(ts[-1], 1.0) and np.isclose(np.diff(ts)[2], 2 / 30)
    assert np.allclose(timestamps(26, 25.0, None, False)[-1], 1.0)


def test_retiming_removes_synthetic_lag5_acceleration():
    # a smooth 30 fps walker sampled with a 30->25 drop: uniform 1/25 time base fakes a lag-5 period
    t30 = np.arange(0, 60, 1 / 30)
    keep = np.array([i for i in range(len(t30)) if i % 6 != 3])
    x = np.sin(2 * np.pi * 0.3 * t30[keep]) * 3
    n = len(keep)
    gt = np.stack([np.arange(1, n + 1), np.ones(n), x, np.zeros(n), np.ones(n), np.ones(n)], 1)
    a_u, _ = gt_accel(gt, np.arange(n) / 25.0)
    a_r, _ = gt_accel(gt, t30[keep] - t30[keep][0])
    assert lag5_excess(pooled_acf(a_u)) > 0.5 and abs(lag5_excess(pooled_acf(a_r))) < 0.05


def test_detect_period_two():
    from permahorizon.hygiene.cadence import detect_period, timestamps_period
    rng = np.random.default_rng(3)
    d = 5 + rng.normal(0, 0.3, 1200)
    d[np.arange(1200) % 2 == 1] *= 1.6
    r = detect_period(d)
    assert r["detected"] and r["period"] == 2 and np.bincount(r["phases"]).argmax() == 1
    ts = timestamps_period(21, 20.0, 2, r["phases"], True)
    assert np.isclose(ts[-1], 1.0)
