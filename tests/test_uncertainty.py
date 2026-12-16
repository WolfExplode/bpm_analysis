import numpy as np
import pytest

from research import rhythm, uncertainty


def synthetic(shift):
    probs = np.eye(3)[[0] * 3000]
    for i, nominal in enumerate(range(20, 3000, 60)):
        t = nominal + shift * (i % 3 - 1)
        probs[t - 5 : t + 6] = [0, 1, 0]
        probs[t + 21 : t + 32] = [0, 0, 1]
    return probs


def test_scale_tracks_displacement_with_constant_nominal_period():
    scales = [uncertainty.decode(synthetic(s))[-1] for s in (0, 4, 8)]
    assert scales[0] < scales[1] < scales[2]
    assert scales[0] < 0.010 and scales[2] > 0.040


@pytest.mark.parametrize("n", [0, 1, 55, 2500])
def test_uninformative_recording_retains_prior(n):
    sounds, path, scale = uncertainty.decode(np.eye(3)[[0] * n])
    assert scale == pytest.approx(0.040)
    assert not any(map(len, sounds))
    assert path.shape[1] == 4


def test_second_pass_uses_only_recording_scale_and_frozen_evidence():
    probs = synthetic(6)
    original = probs.copy()
    (first, second), path, scale = uncertainty.decode(probs)
    expected, trajectory = rhythm.decode_offsets(probs, penalties=uncertainty.penalties(scale))
    np.testing.assert_array_equal(original, probs)
    np.testing.assert_array_equal(first, expected[0])
    np.testing.assert_array_equal(second, expected[1])
    np.testing.assert_array_equal(path, trajectory)
    np.testing.assert_array_equal(uncertainty.penalties(0.04), np.log1p((np.arange(-5, 6) / 2.0) ** 2))


def test_benchmark_matches_standalone_decoder():
    probs = synthetic(4)
    expected, _, scale = uncertainty.decode(probs)

    def worker(job, predictor):
        pred = predictor(None, probs)
        for actual, target in zip(pred["adaptive"], expected):
            np.testing.assert_array_equal(actual, target)
        return [("outside", job, 100, "adaptive", 0, 0, 0, 0)]

    rows = uncertainty.benchmark("record", worker=worker)
    assert rows[0][-1] == pytest.approx(scale * 1000)


def test_varying_scale_opens_and_recovers_in_one_recording(monkeypatch):
    probs = np.concatenate([synthetic(0), synthetic(8), synthetic(0)])
    monkeypatch.setattr(rhythm.state, "probabilities", lambda wav: probs)
    _, path, scales = uncertainty.analyze_varying("example.wav")
    assert len(path) == len(scales)
    for start, stop, regular in [(5, 25, True), (35, 55, False), (65, 85, True)]:
        middle = scales[(path[:, 0] > start) & (path[:, 0] < stop)]
        assert len(middle)
        if regular:
            assert np.median(middle) < 0.01
        else:
            assert np.median(middle) > 0.04


def test_zero_redraw_probability_reproduces_recording_scale():
    probs = synthetic(4)
    _, initial = rhythm.decode_offsets(probs)
    likelihood = uncertainty._likelihood(probs, initial)
    np.testing.assert_allclose(
        uncertainty.smooth_scales(likelihood, reset=0), uncertainty.estimate_scale(probs, initial)
    )
    np.testing.assert_allclose(uncertainty.smooth_scales(likelihood[::-1])[::-1], uncertainty.smooth_scales(likelihood))


@pytest.mark.parametrize("n", [0, 1, 52, 601])
def test_flat_curve_matches_fixed_decoder_at_edges(n):
    probs = np.random.default_rng(n).dirichlet(np.ones(3), size=n)
    fixed, path = rhythm.decode_offsets(probs)
    penalties = np.tile(uncertainty.penalties(0.04), ((n + 1) // 2, 1))
    actual, trajectory = rhythm.decode_offsets(probs, penalties=penalties)
    np.testing.assert_array_equal(trajectory, path)
    for observed, expected in zip(actual, fixed):
        np.testing.assert_array_equal(observed, expected)


def test_reject_incomplete_penalty_curve():
    with pytest.raises(ValueError):
        rhythm.decode_offsets(synthetic(0), penalties=np.zeros((2, 11)))
