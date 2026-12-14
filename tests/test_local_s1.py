import numpy as np

from benchmarking.local_s1 import adaptive_features, change_weights
from benchmarking.local_s1_groups import subgroups


def test_local_features_ignore_seeds_and_keep_schema_without_anchors():
    p = np.zeros((500, 3))
    peaks = np.arange(10, 490, 25)
    p[peaks[::2], 1] = 1
    p[peaks[1::2], 2] = 1
    spectra = np.random.default_rng(1).normal(size=(500, 12))

    def features(seeds, probs):
        return adaptive_features(peaks, np.ones(500), 100, seeds, probs, spectra)

    x = features(peaks, p)
    np.testing.assert_array_equal(x, features(peaks[:0], p))
    assert np.isfinite(x).all()
    empty = features(peaks, p * 0)
    assert empty.shape == x.shape
    assert np.isnan(empty[:, -12:]).all()


def test_transition_weights_are_local_and_bounded():
    labels = np.r_[np.arange(10), np.arange(10, 15, 0.5)]
    np.testing.assert_array_equal(change_weights(np.array([2, 10, 14]), labels), [1, 5, 1])


def test_transition_groups_do_not_cross_label_gaps():
    labels = np.r_[np.arange(10), np.arange(20, 25, 0.5)]
    name = "bike.wav"
    groups = set(subgroups(name, set(), labels, [(0, 9), (20, 25)]))
    assert groups == {"unseen", "exercise", "unseen-exercise"}
    assert "transition" in set(subgroups(name, {name}, labels, [(0, 25)]))
