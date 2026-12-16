import numpy as np

from research import frozen, uncertainty


def test_candidate_update_preserves_non_s1_ratio_and_input():
    probs = np.tile([0.5, 0.2, 0.3], (101, 1))
    original = probs.copy()
    updated = frozen.fuse(probs, np.array([0.2, 0.8]), np.log([2, 0.5]))
    np.testing.assert_array_equal(probs, original)
    np.testing.assert_allclose(updated.sum(axis=1), 1)
    np.testing.assert_allclose(updated[:, 2] / updated[:, 0], 0.6)
    np.testing.assert_allclose(updated[[20, 80], 1], [1 / 3, 1 / 9])
    np.testing.assert_allclose(updated[50], original[50])


def test_three_paths_share_costs_and_only_final_path_uses_phase(monkeypatch):
    probs = np.tile([0.5, 0.2, 0.3], (201, 1))
    inputs = dict(
        raw=np.array([10, 40, 80, 110]),
        env=np.ones(201),
        sr=100,
        first=np.array([10, 80]),
        probs=probs,
        spec=np.zeros((201, 29)),
    )
    calls = []
    original = frozen.rhythm.decode_offsets

    def capture(q, **kwargs):
        calls.append((q, kwargs.get("penalties")))
        return original(q, **kwargs)

    def classify(peaks, env, sr, first, frames, evidence):
        np.testing.assert_array_equal(first, inputs["first"])
        return np.ones(len(peaks))

    monkeypatch.setattr(frozen.rhythm, "decode_offsets", capture)
    monkeypatch.setattr(frozen.sc, "classify_sounds", classify)
    monkeypatch.setattr(frozen.sc, "_combine_phase_scores", lambda t, x, e, scores: -scores)
    assert set(frozen.predictions(inputs)) == {"varying", "s1", "phase"}
    assert len(calls) == 4
    assert calls[0][1] is None
    cnn, s1, phase = calls[1:]
    assert cnn[1] is s1[1] is phase[1]
    assert cnn[0] is probs
    assert s1[0][10, 1] > probs[10, 1] > phase[0][10, 1]


def test_no_candidates_preserves_cnn_output():
    probs = np.tile([1.0, 0, 0], (200, 1))
    empty = np.array([], dtype=int)
    result = frozen.predictions(
        dict(raw=empty, env=np.zeros(200), sr=100, first=empty, probs=probs, spec=np.zeros((200, 29)))
    )
    for sounds in result.values():
        assert not any(map(len, sounds))


def test_empty_timing_path():
    sounds, path, scales = uncertainty._varying(np.empty((0, 3)), np.empty((0, 4)))
    assert not any(map(len, sounds))
    assert len(path) == len(scales) == 0
