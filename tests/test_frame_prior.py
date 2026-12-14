"""Checks for the heuristic-free S1 benchmark."""
import numpy as np
import pytest

from benchmarking import frame_prior as fp


def test_local_period_and_phase_support():
    probs = np.zeros((1200, 3))
    probs[25::60, 1] = 1
    probs[50::60, 2] = 1
    _, rr = fp.local_period(probs)
    np.testing.assert_array_equal(rr, 60)
    p, support, opposition = fp.frame_seeds(np.array([625, 650]), 100, probs)
    np.testing.assert_array_equal(p, [1, 0])
    np.testing.assert_array_equal(support, [1, 0])
    np.testing.assert_array_equal(opposition, [0, 1])


@pytest.mark.parametrize("length", [10, 1000])
def test_no_period_gives_no_adjacent_evidence(length):
    _, support, opposition = fp.frame_seeds(np.array([2, 5]), 100, np.full((length, 3), 1 / 3))
    np.testing.assert_array_equal(support, 0)
    np.testing.assert_array_equal(opposition, 0)


def test_s2_assignment_stays_inside_cycle_and_rejects_weak_peaks():
    first = np.array([25, 55, 130])
    raw = np.array([25, 26, 45, 55, 75, 102, 130])
    probs = np.zeros((160, 3))
    probs[45, 2] = 0.8
    probs[55, 2] = 1
    probs[75, 2] = 0.4
    assert fp.frame_pairs(first, raw, 100, probs) == [(25, 45)]


def test_replacement_never_calls_heuristic_passes(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("experiment called a heuristic pass")

    monkeypatch.setattr(fp.run, "_run_pass1", forbidden)
    monkeypatch.setattr(fp.run, "PeakClassifier", forbidden)
    monkeypatch.setattr(fp, "study_model", lambda name: fp.sc._model())
    probs = np.zeros((300, 3))
    probs[25::60, 1] = 1
    probs[50::60, 2] = 1
    raw = np.array([25, 50, 85, 110, 145, 170, 205, 230, 265, 290])
    env = np.zeros(300)
    env[raw] = 1
    result = dict((name, first) for name, first, _ in fp.detect(raw, env, 100, probs, np.zeros((300, 10)), fp.VARIANTS))
    assert tuple(result) == fp.VARIANTS
    for first in result.values():
        assert np.all(np.diff(first) > 0)
