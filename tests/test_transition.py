"""Regression checks for the single-classifier experiment."""

import numpy as np

from benchmarking import transition as tr


def test_projection_uses_distinct_intervals_on_each_side(monkeypatch):
    probs = np.zeros((500, 3))
    probs[[120, 240], 1] = 1
    probs[[140, 260], 2] = 1
    monkeypatch.setattr(tr.fp, "local_period", lambda p: (np.array([50, 200, 350]), np.array([80, 60, 40])))
    first, second = tr.directional_prior(np.array([2.0]), probs)
    np.testing.assert_array_equal(first, [1])
    np.testing.assert_array_equal(second, [0])


def test_missing_period_and_no_candidates():
    probs = np.zeros((500, 3))
    np.testing.assert_array_equal(tr.directional_prior(np.array([0.0, 1.0]), probs), 0)
    raw = np.array([], dtype=int)
    for _, first, pairs in tr.detect(raw, np.zeros(500), 100, probs, None, tr.VARIANTS):
        assert not len(first) and not pairs


def test_midpoint_retains_envelope_and_distant_proposals():
    actual = tr.center(np.array([10, 40, 62, 100]), np.array([10, 46, 55, 109]), 100)
    np.testing.assert_array_equal(actual, [10, 43, 58, 100])


def test_transition_windows_merge_and_do_not_bridge_annotation_gaps():
    beats = np.r_[0, np.cumsum([1.0] * 12 + [0.5] * 12)]
    assert tr.transition_windows(beats, [(0, 11), (12, 18)]) == []
    regions = tr.transition_windows(beats, [(0, 18)])
    assert len(regions) == 1 and regions[0][0] < 12 < regions[0][1]


def test_region_scoring_matches_globally_then_filters_unmatched_events():
    def score(regions):
        return tr.fp.counts(
            np.array([1.0, 2.0, 3.0]),
            np.array([0.99, 1.5, 2.01, 4.0]),
            np.array([]),
            np.array([[0.0, 5.0]]),
            True,
            0.1,
            regions=regions,
        )

    assert score(None) == [2, 1, 2, 0]
    assert score([(1.0, 2.0)]) == [2, 0, 1, 0]
    assert score([]) == [0, 0, 0, 0]


def test_single_model_without_heuristic_calls(monkeypatch):
    calls = []

    def forbidden(*args, **kwargs):
        raise AssertionError("unexpected legacy score or heuristic")

    monkeypatch.setattr(tr.fp.run, "_run_pass1", forbidden)
    monkeypatch.setattr(tr.fp.run, "PeakClassifier", forbidden)
    monkeypatch.setattr(tr.sc, "classify_sounds", forbidden)
    monkeypatch.setattr(tr.sc, "_combine_phase_scores", forbidden)
    monkeypatch.setattr(tr.fp, "study_model", lambda name: calls.append(name))
    monkeypatch.setattr(tr.sc, "_tree_scores", lambda x, model: np.full(len(x), 3.0))
    probs = np.zeros((500, 3))
    probs[25::60, 1] = 1
    raw = np.arange(25, 500, 60)
    results = list(tr.detect(raw, np.ones(500), 100, probs, np.zeros((500, 10)), tr.VARIANTS))
    assert calls == ["transition"]
    assert tuple(name for name, _, _ in results) == tr.VARIANTS
    for _, first, _ in results:
        np.testing.assert_array_equal(first, raw)
