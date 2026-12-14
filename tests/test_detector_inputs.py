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
