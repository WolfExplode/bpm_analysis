import numpy as np

from pcg.engine.correction import _frequent_s1_noise_overlap
from pcg.engine.frame_model import peak_features
from pcg.engine.phase_model import phase_features
from pcg.engine.sound_classifier import _combine_phase_scores, _model, _tree_scores


def test_phase_features_preserve_direction_and_clip_at_edges():
    times = np.array([0., 0.25, 0.8, 1.05, 1.6, 1.85])
    spectra = np.zeros((186, 29))
    spectra[-1] = 5
    probs = np.zeros((186, 3))
    probs[::80, 1] = 1
    features = phase_features(times, spectra, probs)
    assert features.shape[0] == len(times)
    np.testing.assert_array_equal(features[0, :9], 0)
    np.testing.assert_array_equal(features[:, 9], [1, 0, 1, 0, 1, 0])
    assert np.isfinite(features).all()
    evidence = peak_features(times, probs)
    phase = _tree_scores(features, _model("phase_model.npz"))
    assert np.isfinite(phase).all()
    np.testing.assert_allclose(_combine_phase_scores(times, spectra, evidence, np.zeros(6)), 0.75 * phase)
    strong = np.array([12., -12.] * 3)
    np.testing.assert_array_equal(_combine_phase_scores(times, spectra, evidence, strong), strong)


def test_frequent_noise_overlap_uses_sound_count_and_exempts_initial_window():
    spans = [(i, i + 10, "S1", {}) for i in range(0, 800, 100)]
    assert not _frequent_s1_noise_overlap(spans, [(0, 10), (100, 105)], 800)
    assert not _frequent_s1_noise_overlap(spans, [(101, 107), (102, 109)], 800)
    assert _frequent_s1_noise_overlap(spans, [(101, 107), (207, 209)], 800)
    assert not _frequent_s1_noise_overlap(spans[:7], [(101, 107), (207, 209)], 800)
