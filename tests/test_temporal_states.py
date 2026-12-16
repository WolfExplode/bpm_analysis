import numpy as np

from research import temporal_states as model


def test_crops_never_cross_recording_boundaries():
    # Two contiguous recordings with raw indices [0,3) and [3,6).
    result = model.crop_indices(np.array([2, 3]), np.array([0, 3]), np.array([3, 6]), np.arange(-2, 3))
    np.testing.assert_array_equal(result, [[1, 2, 3, 0, 0], [0, 0, 4, 5, 6]])


def test_features_preserve_zero_probabilities_and_are_finite():
    probs = np.eye(3, dtype=np.float32)
    x = model.features(probs)
    assert x.shape == (3, 6)
    np.testing.assert_array_equal(x[:, :3], probs)
    assert np.isfinite(x).all()


def test_refinement_has_no_postprocessing(monkeypatch):
    probs = np.eye(3, dtype=np.float32)[[0, 1, 2, 1, 0]]
    weights = dict(
        in_w=np.eye(3, 6, dtype=np.float32)[:, :, None],
        in_b=np.zeros(3),
        out_w=np.eye(3, dtype=np.float32)[:, :, None],
        out_b=np.zeros(3),
        dilations=[],
    )
    monkeypatch.setattr(model, "load", lambda name: weights)
    monkeypatch.setattr(model.base, "load", lambda name: None)
    monkeypatch.setattr(model.state, "probabilities", lambda wav, w: probs)
    assert model.analyze("test.wav") == model.state.states(probs)
    assert model.refine(probs[:0]).shape == (0, 3)
    np.testing.assert_allclose(model.refine(probs).sum(axis=1), 1, atol=1e-6)


def test_context_control_has_same_depth():
    assert len(model.DILATIONS["local"]) == len(model.DILATIONS["temporal"])
    assert 5 + 2 * sum(model.DILATIONS["temporal"]) == 2065
    assert 5 + 2 * sum(model.DILATIONS["local"]) == 31
