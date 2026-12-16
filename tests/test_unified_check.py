import numpy as np
import pytest

from research import unified_check as study


def sample():
    rng = np.random.default_rng(42)
    return (
        np.array([0, 25, 78, 96, 143, 171, 199]),
        rng.random(200),
        100,
        rng.random((200, 3)),
        rng.normal(size=(200, 29)),
    )


def test_compact_features_match_training_columns_at_recording_edges():
    args = sample()
    full = study.ns.features(*args).astype(np.float32)
    compact = study.compact_features(*args)
    assert compact.shape == (7, 44)
    np.testing.assert_array_equal(compact, full[:, study.COLUMNS])


@pytest.mark.parametrize("variant", ["compact", "single"])
def test_unified_decoder_needs_no_heuristic_seeds_or_timing_bonus(monkeypatch, variant):
    def forbidden(*args, **kwargs):
        pytest.fail("unexpected extra classifier or timing adjustment")

    for module, func in [
        (study.fp.run, "_run_pass1"),
        (study.fp.run, "PeakClassifier"),
        (study.fp.sc, "classify_sounds"),
        (study.fp.sc, "_combine_phase_scores"),
        (study.fp, "frame_seeds"),
        (study.ns, "directional_prior"),
    ]:
        monkeypatch.setattr(module, func, forbidden)
    if variant == "compact":
        monkeypatch.setattr(study.ns, "features", forbidden)
    monkeypatch.setattr(study, "model", lambda key, fold: key)
    calls = []

    def classify(x, key):
        calls.append((x.shape[1], key))
        return np.ones(len(x))

    monkeypatch.setattr(study.fp.sc, "_tree_scores", classify)
    [(name, first, pairs)] = study.detect(*sample(), [variant])
    assert name == variant
    assert calls == ([(44, "compact")] if variant == "compact" else [(182, "low")])
    assert len(first) and all(a in first and a < b for a, b in pairs)


def test_empty_recording_needs_no_trained_weights():
    raw = np.array([], dtype=int)
    results = list(study.detect(raw, np.zeros(200), 100, np.zeros((200, 3)), np.zeros((200, 29))))
    assert len(results) == len(study.MODELS)
    assert all(not len(first) and not pairs for _, first, pairs in results)
