import numpy as np
import pytest

from research import unified_phase as study


def test_context_tracks_order_clips_edges_and_preserves_phase_channels():
    probs = np.zeros((140, 3))
    probs[:10, 1] = 1
    probs[60:70, 2] = 0.75
    x = study.context(np.array([0, 60, 139]), 100, probs).reshape(3, 12, 2)
    np.testing.assert_array_equal(x[0, :6], 0)
    np.testing.assert_array_equal(x[0, 6], [1, 0])
    np.testing.assert_array_equal(x[1, 0], [1, 0])
    np.testing.assert_array_equal(x[1, 6], [0, 0.75])
    np.testing.assert_array_equal(x[2], 0)


def test_s2_targets_preserve_s1_when_a_proposal_is_shared():
    times = np.array([0.2, 0.3, 0.7, 0.75])
    s1 = np.array([1, 0, 0, 0])
    y = study.phase_targets(times, s1, np.array([0.21, 0.72]))
    np.testing.assert_array_equal(y, [1, 0, 2, 0])


def test_confusable_sound_weight_uses_opposite_frame_probability():
    x = np.zeros((3, 182))
    x[:, 83:85] = [[0.7, 0.2], [0.3, 0.6], [0.1, 0.9]]
    weights = study.training_weights(x, np.array([1, 2, 0]), 4)
    np.testing.assert_allclose(weights, [1.8, 2.2, 1.0])


def test_phase_log_odds_are_stable_and_compare_s1_to_both_alternatives(monkeypatch):
    monkeypatch.setattr(study, "load", lambda name, k: k)
    monkeypatch.setattr(study.fp.sc, "_tree_scores", lambda x, k: x[:, k])
    x = np.array([[1000, 1000, 1000], [0, np.log(9), np.log(2)]])
    np.testing.assert_allclose(study.phase_logits(x), [-np.log(2), np.log(3)])


@pytest.mark.parametrize(
    "first, second, expected",
    [
        ([0.21], [0.45], (2, 0, 0, 0)),
        ([0.45], [0.21], (0, 2, 2, 2)),
        ([0.21, 0.23], [], (1, 1, 1, 0)),
        ([], [], (0, 2, 0, 0)),
    ],
)
def test_mutual_nearest_counts_wrong_labels_separately_from_misses(first, second, expected):
    assert study.phase_counts([0.2], [0.45], first, second, 0.06) == expected
