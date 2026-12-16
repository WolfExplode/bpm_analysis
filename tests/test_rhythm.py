import numpy as np
import pytest

from research import rhythm


def sequence():
    probs = np.eye(3)[[0] * 600]
    for t in range(10, 600, 60):
        probs[t - 5 : t + 6] = [0, 1, 0]
        probs[t + 21 : t + 32] = [0, 0, 1]
    return probs


def test_neighboring_beats_disambiguate_late_second_sound():
    probs = sequence()
    probs[210:223] = [0.25, 0, 0.75]
    probs[225:236] = [0, 0, 1]
    original = probs.copy()
    (_, independent), _ = rhythm.decode(probs, jump_cost=0)
    (first, second), path = rhythm.decode(probs)
    assert independent[3] == pytest.approx(2.30)
    np.testing.assert_allclose(first, np.arange(10, 600, 60) / 100)
    np.testing.assert_allclose(second, first + 0.26)
    np.testing.assert_allclose(np.diff(path[:, 0]), path[:-1, 1])
    np.testing.assert_array_equal(probs, original)


def test_missing_sound_preserves_latent_timing_without_inserting_an_event():
    probs = sequence()
    probs[210:223] = [1, 0, 0]
    (first, second), path = rhythm.decode(probs)
    np.testing.assert_allclose(second, np.delete(first + 0.26, 3))
    np.testing.assert_allclose(path[:, 1], 0.60)


@pytest.mark.parametrize("n", [0, 1, 200])
def test_background(n):
    sounds, path = rhythm.decode(np.eye(3)[[0] * n])
    assert not any(map(len, sounds))
    assert path.shape[1] == 3


def test_laplace_sweep_matches_exhaustive_predecessors():
    scores = np.random.default_rng(42).normal(size=80)
    origins = np.arange(len(scores))
    exhaustive = scores[None, :] - 0.45 * np.abs(origins[None, :] - origins[:, None])
    rhythm._spread(scores, origins, 0.45)
    np.testing.assert_allclose(scores, exhaustive.max(axis=1))
    np.testing.assert_array_equal(origins, exhaustive.argmax(axis=1))


@pytest.mark.parametrize("shift", [-10, 8])
def test_isolated_displacement_keeps_latent_period_constant(shift):
    probs = sequence()
    probs[235:295] = [1, 0, 0]
    probs[245 + shift : 256 + shift] = [0, 1, 0]
    probs[271 + shift : 282 + shift] = [0, 0, 1]
    (first, second), path = rhythm.decode_offsets(probs)
    expected = np.arange(10, 600, 60) / 100
    np.testing.assert_allclose(path[:, 0], expected)
    np.testing.assert_allclose(path[:, 1], 0.6)
    expected[4] += shift / 100
    np.testing.assert_allclose(first, expected)
    np.testing.assert_allclose(second, first + 0.26)
    np.testing.assert_allclose(path[:, 3], expected - path[:, 0], atol=1e-12)


def test_displacement_tracks_sustained_tempo_change():
    starts = np.r_[np.arange(10, 610, 60), np.arange(610, 1410, 80)]
    probs = np.eye(3)[[0] * 1410]
    for t in starts:
        probs[t - 5 : t + 6] = [0, 1, 0]
        probs[t + 21 : t + 32] = [0, 0, 1]
    (first, _), path = rhythm.decode_offsets(probs)
    np.testing.assert_allclose(first, starts / 100)
    np.testing.assert_allclose(path[1:8, 1], 0.60)
    np.testing.assert_allclose(path[-8:-1, 1], 0.80)


@pytest.mark.parametrize("n", [0, 1, 17, 301, 2700])
def test_displaced_pairs_stay_ordered_through_edges(n):
    probs = np.random.default_rng(n).dirichlet(np.ones(3), size=n)
    sounds, path = rhythm.decode_offsets(probs)
    assert path.shape[1] == 4
    first = path[:, 0] + path[:, 3]
    assert np.all(first[:-1] + path[:-1, 2] < first[1:])
    for times in sounds:
        assert np.all((times >= 0) & (times < n / 100))
