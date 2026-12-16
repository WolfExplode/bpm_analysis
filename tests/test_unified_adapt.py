import numpy as np

from research import unified_adapt as study


def test_no_self_support_and_no_recording_memory():
    spec = np.ones((50, 4))
    probs = np.zeros((50, 3))
    probs[13:38, 1] = 1
    stats = study.profiles(spec, probs)
    np.testing.assert_allclose(stats[25], 0)
    assert stats[0, 6] > 0
    np.testing.assert_allclose(study.profiles(spec, np.zeros_like(probs)), 0)


def test_local_and_whole_recording_templates_and_soft_weights():
    spec = np.ones((800, 4))
    probs = np.zeros((800, 3))
    probs[650, 2] = 0.5
    stats = study.profiles(spec, probs)
    np.testing.assert_allclose(stats[0, 12:15], [0.2, 0.2, np.log1p(0.25)])
    np.testing.assert_allclose(stats[0, 15:], 0)
    np.testing.assert_allclose(stats[100, 15:], stats[0, 12:15])
    np.testing.assert_allclose(stats[:, :12], 0)


def test_matching_and_opposite_spectra():
    spec = np.ones((100, 4))
    spec[-10:] *= -1
    probs = np.zeros((100, 3))
    probs[50, 1] = 1
    stats = study.profiles(spec, probs)
    np.testing.assert_allclose(stats[[0, -1], 6], [0.5, -0.5])


def test_refinement_normalizes_and_calibration_ignores_profiles(monkeypatch):
    weights = dict(mean=np.zeros(21), scale=np.ones(21), w=np.eye(21), b=0, v=np.eye(21, 3, -3), c=0)
    monkeypatch.setattr(study, "load", lambda name: weights)
    x = np.zeros((2, 21))
    x[:, :3] = [0.1, 0.4, 0.5]
    x[0, 4] = 1
    before = x.copy()
    np.testing.assert_allclose(study.refine(x, "calibrated"), x[:, :3])
    q = study.refine(x, "adaptive")
    np.testing.assert_allclose(q.sum(axis=1), 1)
    assert q[0, 1] > q[1, 1]
    np.testing.assert_array_equal(x, before)


def test_phase_only_keeps_heartbeat_mass(monkeypatch):
    weights = dict(mean=np.zeros(21), scale=np.ones(21), w=np.eye(21), b=0, v=np.eye(21, 3), c=[2, 1, -1])
    monkeypatch.setattr(study, "load", lambda name: weights)
    x = np.zeros((2, 21))
    x[:, :3] = [[0.8, 0.1, 0.1], [1, 0, 0]]
    q = study.refine(x, "phase_only")
    np.testing.assert_array_equal(q[:, 0], x[:, 0])
    np.testing.assert_allclose(q[:, 1:].sum(axis=1), x[:, 1:3].sum(axis=1))
    assert q[0, 1] > q[0, 2]


def test_similarity_mask_retains_only_probabilities_and_dot_products():
    x = np.ones((1, 21))
    study.mask_profiles(x, "similarity")
    np.testing.assert_array_equal(np.flatnonzero(x), [0, 1, 2, 3, 6, 9, 12, 15, 18])
