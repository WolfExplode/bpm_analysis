import numpy as np

from research.kalman_events import SR, track


def test_recover_gap_only_with_peak_and_phase_clearance():
    events = np.array([0.5, 1.0, 1.5, 2.5])
    env = np.zeros(3 * SR)
    np.testing.assert_equal(track(events, np.array([]), env), events)
    env[2 * SR] = 1
    np.testing.assert_equal(track(events, np.array([2.04]), env), events)
    np.testing.assert_equal(track(events, np.array([]), env), [0.5, 1.0, 1.5, 2.0, 2.5])


def test_shape_gate_rejects_dissimilar_replacement():
    events = np.array([0.5, 1.0, 1.5, 2.1])
    env = np.zeros(3 * SR)
    env[2 * SR] = 1
    other = np.array([])
    assert track(events, other, env, relocate=True)[-1] == 2.0
    np.testing.assert_equal(track(events, other, env, relocate=True, template=True), events)
    env[(events[:3] * SR).astype(int)] = 1
    assert track(events, other, env, relocate=True, template=True)[-1] == 2.0
