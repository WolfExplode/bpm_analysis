"""Regression tests for shared detector inputs and batched tree traversal."""

import numpy as np
import pandas as pd
import pytest

from pcg.engine.classifier import PeakClassifier
from pcg.engine.config import DEFAULT_PARAMS
from pcg.engine.sound_classifier import _model, _tree_scores


@pytest.mark.parametrize("filename", ["s1_classifier.npz", "phase_model.npz"])
def test_batched_tree_scores_match_sequential_accumulation(filename):
    model = _model(filename)
    rng = np.random.default_rng(17)
    x = rng.normal(size=(1031, int(model["feature"].max()) + 1))
    x[::11] = np.nan
    rows = np.arange(len(x))
    expected = np.full(len(x), model["bias"].item())
    for tree in range(len(model["feature"])):
        node = np.zeros(len(x), dtype=int)
        for _ in range(model["depth"].item()):
            col = model["feature"][tree, node]
            value = x[rows, np.maximum(col, 0)]
            left = value <= model["threshold"][tree, node]
            if "missing_left" in model:
                left = np.where(np.isnan(value), model["missing_left"][tree, node], left)
            child = np.where(left, model["left"][tree, node], model["right"][tree, node])
            node = np.where(col < 0, node, child)
        expected += model["value"][tree, node]
    np.testing.assert_array_equal(_tree_scores(x, model), expected)
    assert _tree_scores(x[:0], model).size == 0


def test_second_pass_reuses_only_candidate_inputs(monkeypatch):
    env = np.zeros(3000)
    env[100::600] = 1
    env[265::600] = 0.7
    args = (pd.Series(np.zeros_like(env)), np.arange(30, 3000, 100), None, None)
    first = PeakClassifier(env, 600, DEFAULT_PARAMS.copy(), 70, *args)
    first.classify_peaks()
    expected = PeakClassifier(env, 600, DEFAULT_PARAMS.copy(), 60, *args).classify_peaks()

    def unexpected(*args):
        pytest.fail("second pass repeated peak extraction")

    monkeypatch.setattr(PeakClassifier, "_find_raw_peaks", unexpected)
    second = PeakClassifier(env, 600, DEFAULT_PARAMS.copy(), 60, *args, candidates=first.candidates)
    assert second.state.candidate_beats == []
    assert second.state.peak_classifications is not first.state.peak_classifications
    assert second.state.peak_prominence_detail_cache is first.state.peak_prominence_detail_cache
    actual = second.classify_peaks()
    np.testing.assert_array_equal(actual[0], expected[0])
    np.testing.assert_array_equal(actual[1], expected[1])
    assert actual[2]["s1_s2_pairs"] == expected[2]["s1_s2_pairs"]


@pytest.mark.parametrize(
    "lookahead,accept,expected",
    [
        (True, 250, [250]),
        (True, 190, [250, 190]),
        (True, None, [250, 190]),
        (False, 190, [190]),
        (False, 250, [190, 250]),
    ],
)
def test_pair_candidates_are_scored_once_in_preference_order(monkeypatch, lookahead, accept, expected):
    from pcg.engine.classifier import PeakCandidates
    from pcg.engine.peak_utils import PeakType

    env = np.zeros(400)
    peaks = np.array([100, 190, 250])
    env[peaks] = [1.0, 0.1, 0.8]
    candidates = PeakCandidates(peaks, {i: {"prominence": env[i]} for i in peaks})
    classifier = PeakClassifier(
        env, 600, dict(DEFAULT_PARAMS, enable_lookahead_skipping=lookahead), 80,
        pd.Series(np.zeros_like(env)), np.array([], dtype=int), None, None, candidates=candidates,
    )
    calls = []

    def attempt(state, s1, s2, ratio):
        calls.append(s2)
        return s2 == accept, [{"step": "Final", "result": 0.8, "candidate": s2}], {}

    monkeypatch.setattr(classifier.pairing_engine, "attempt_pair", attempt)
    classifier._process_peak_pair(100)
    assert calls == expected
    state = classifier.state
    assert state.paired_s2 == ({} if accept is None else {100: accept})
    assert len(state.s1_s2_interval_history) == int(accept is not None)
    assert len(state.s1_s2_contractility_history) == int(accept is not None)
    assert len(state.recent_s1_outcomes) == 1
    if accept is None:
        assert state.peak_classifications[100]["sections"][0]["steps"][0]["candidate"] == 190
    if accept == 250:
        assert state.peak_classifications[190]["peak_type"] == PeakType.NOISE.value
        assert state.loop_idx == 3


def test_prior_interpolates_at_candidates_and_holds_endpoints():
    from pcg.engine.classifier import PeakCandidates

    env = np.zeros(600)
    prior = {"curve_times": np.array([0.2, 0.6]), "curve_bpm": np.array([80, 100])}
    classifier = PeakClassifier(
        env, 600, DEFAULT_PARAMS.copy(), 70, pd.Series(env), np.array([], dtype=int),
        None, None, pass1_bpm=prior, candidates=PeakCandidates(np.array([60, 240, 540]), {}),
    )
    np.testing.assert_allclose(classifier.bpm_prior, [80, 90, 100])


def test_shared_pair_adjustment_handles_asymmetric_ramps_and_clamps():
    from pcg.engine.confidence_engine import _pair_adjustment

    values = [0, 2, 3, 4, 5, 7, 9, 12, 16]
    results = [_pair_adjustment(v, 5, 3, 9, 1, 15, 0.2, 0.6) for v in values]
    np.testing.assert_allclose(results, [
        (0, 0.6), (0, 0.3), (0, 0), (0.1, 0), (0.2, 0),
        (0.1, 0), (0, 0), (0, 0.3), (0, 0.6),
    ])
