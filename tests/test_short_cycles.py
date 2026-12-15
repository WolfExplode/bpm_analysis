"""Short-cycle guard and S2 search margins in the simplified detector."""

import numpy as np

from benchmarking import short_cycles as study


def test_short_cost_is_soft_and_only_applies_below_300_ms():
    np.testing.assert_allclose(study.short_cost(np.array([0.2, 0.25, 0.3, 0.6])), [3, 1.5, 0, 0])
    times = np.array([0.0, 0.2])
    scores = np.array([3.0, 0.0])
    decode = study.sc._decode_cycles
    np.testing.assert_array_equal(decode(times, scores), [True, True])
    np.testing.assert_array_equal(decode(times, scores, interval_cost=study.short_cost), [True, False])
    np.testing.assert_array_equal(decode(times, scores + 4, interval_cost=study.short_cost), [True, True])


def test_margin_search_ignores_both_edges_of_cycle():
    probs = np.zeros((100, 3))
    probs[[8, 20, 35], 2] = [0.99, 0.7, 0.95]
    args = np.array([0, 40]), np.array([8, 20, 35]), 100, probs
    assert study.fp.frame_pairs(*args) == [(0, 8)]
    assert study.fp.frame_pairs(*args, after=0.10, before=0.08) == [(0, 20)]


def test_new_variants_share_one_model_and_skip_legacy_stages(monkeypatch):
    calls = []

    def forbidden(*args, **kwargs):
        raise AssertionError("legacy detector called")

    monkeypatch.setattr(study.fp.run, "_run_pass1", forbidden)
    monkeypatch.setattr(study.fp.run, "PeakClassifier", forbidden)
    monkeypatch.setattr(study.sc, "classify_sounds", forbidden)
    monkeypatch.setattr(study.sc, "_combine_phase_scores", forbidden)
    monkeypatch.setattr(study.fp, "study_model", lambda name: calls.append(name))
    monkeypatch.setattr(study.sc, "_tree_scores", lambda x, model: np.full(len(x), 3.0))
    probs = np.zeros((500, 3))
    raw = np.arange(25, 500, 60)
    probs[raw, 1] = 1
    variants = study.VARIANTS[1:]
    results = list(study.detect(raw, np.ones(500), 100, probs, np.zeros((500, 10)), variants))
    assert calls == ["live"]
    assert tuple(name for name, _, _ in results) == variants
    for _, first, _ in results:
        np.testing.assert_array_equal(first, raw)


def test_irregular_windows_require_repeated_changes_in_same_labeled_span():
    beats = np.r_[0, np.cumsum([1.0] * 8 + [0.5, 1.0, 0.5] + [0.5] * 6)]
    regions = study.irregular_windows(beats, [(0, beats[-1])])
    assert regions == [(7, 8.5), (8, 9.5), (8.5, 10)]
    assert study.irregular_windows(beats, [(0, 8), (8.5, beats[-1])]) == []
