import numpy as np

from research.noise_study import N_CONTEXT, acoustic_context, folds, targets


def test_noise_features_distinguish_peak_from_background():
    spec = np.ones((301, 29))
    spec[150, :4] = 4
    x = acoustic_context(np.array([0, 900, 1800]), 600, spec)
    assert x.shape == (3, N_CONTEXT)
    np.testing.assert_array_equal(x[:, :4], 1)
    np.testing.assert_array_equal(x[:, 4:8], 0)
    np.testing.assert_array_equal(x[:, 8:], [[0] * 4, [3, 0, 0, 0], [0] * 4])


def test_ecg_proxy_selects_only_nearest_peak_within_training_tolerance():
    times = np.array([0.05, 0.47, 0.51, 1.0, 2.0])
    refs = np.array([0, 0.5, 1.1, 2.05])
    assert targets(times, refs).tolist() == [True, False, True, False, True]
    assert not targets(times, np.array([])).any()
    assert not targets(np.array([]), refs).size


def test_split_keeps_sessions_of_every_participant_together():
    names = [f"NCC_{person}_{visit}" for person in range(10) for visit in (1, 2)]
    split = folds(names)
    assert set(split.values()) == set(range(5))
    for person in range(10):
        assert split[f"NCC_{person}_1"] == split[f"NCC_{person}_2"]


def test_local_context_excludes_same_sound_and_distant_candidates():
    from research.noise_weights import local_features

    x = np.ones((3, 182), dtype=np.float32)
    peaks = np.array([100, 150, 7200])
    probs = np.full((800, 3), 1 / 3)
    np.testing.assert_array_equal(local_features(x, peaks, 1000, probs), np.zeros((3, 8)))


def test_local_context_compares_s1_s2_and_background():
    from research.noise_weights import local_features

    x = np.zeros((4, 182), dtype=np.float32)
    x[[0, 1], -1] = 1
    x[2, -2] = 1
    x[3, -1] = -1
    probs = np.zeros((500, 3))
    probs[100, 1] = probs[200, 1] = probs[300, 2] = 1
    peaks = np.array([1000, 2000, 3000, 4000])
    context = local_features(x, peaks, 1000, probs)
    np.testing.assert_allclose(context[0], [1, 1, 0, 1, -1, 1, 2, 1])
    probs[100] = [0, 0, 1]
    np.testing.assert_array_equal(context[0], local_features(x, peaks, 1000, probs)[0])
