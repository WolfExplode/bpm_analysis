import numpy as np

from research import unified_s2 as study


def test_delay_targets_ignore_gaps_and_ambiguous_cycles():
    first = np.arange(6)
    second = np.array([0.2, 1.2, 1.3, 3.1, 4.25])
    j, y = study.targets(first, second, [(0, 3), (4, 5)])
    np.testing.assert_array_equal(j, [0, 4])
    np.testing.assert_allclose(y, [0.2, 0.25])


def test_trace_aligns_s2_channel_pads_tail_and_pools_same_lag():
    probs = np.zeros((910, 3))
    probs[:, 1] = 1
    probs[20::100, 2] = 0.8
    probs[420, 2] = 0
    x = study.traces(np.arange(10) * 1000, 1000, probs)
    assert x.shape == (10, 120)
    assert x[4, 20] == 0
    assert x[4, 80] == 0.8
    np.testing.assert_array_equal(x[-1, :60], 0)


def test_rank_uses_only_interior_proposals_and_skips_empty_cycles():
    peaks = np.array([0, 10, 15, 20, 40, 55])
    scores = np.array([8, -2, -1, 9, 8, 1])
    assert study.ranked_pairs(np.array([0, 20, 40]), peaks, scores) == [(0, 15)]


def test_direct_delay_can_land_between_peaks_and_stays_in_cycle(monkeypatch):
    monkeypatch.setattr(study, "regressor", lambda name: None)
    monkeypatch.setattr(study.fp.sc, "_tree_scores", lambda x, model: np.array([0.237, 0.34]))
    probs = np.zeros((100, 3))
    assert study.delay_pairs(np.array([0, 500, 800]), 1000, probs) == [(0, 237), (500, 799)]
    assert study.delay_pairs(np.array([0]), 1000, probs) == []


def test_cycle_features_use_rr_and_normalize_envelope_without_dividing_by_zero():
    probs = np.zeros((150, 3))
    env = np.zeros(1500)
    env[150], env[160] = 4, 2
    x = study.cycle_features(np.array([0, 600, 1400]), 1000, probs, env)
    np.testing.assert_array_equal(x[:, :120], 0)
    np.testing.assert_allclose(x[:, 120], [0.6, 0.8])
    np.testing.assert_allclose(x[0, 136:138], [1, 0.5])
    np.testing.assert_array_equal(x[1, 121:], 0)
