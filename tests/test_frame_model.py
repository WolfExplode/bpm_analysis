import numpy as np
import pytest

from pcg.engine import frame_model


def test_frame_inputs_one_row_per_10_ms_and_gain_invariant():
    rate = 600
    t = np.arange(rate * 3) / rate
    audio = np.sin(2 * np.pi * 50 * t) * (1 + (t % 0.8 < 0.1))
    x = frame_model.frame_inputs(audio, rate)
    assert x.shape[0] == 300
    np.testing.assert_allclose(frame_model.frame_inputs(audio * 40, rate), x, atol=1e-4)


def test_conv_matches_direct_dilated_convolution():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(20, 2)).astype(np.float32)
    w = rng.normal(size=(3, 2, 3)).astype(np.float32)
    b = np.zeros(3, dtype=np.float32)
    out = frame_model._conv(x, w, b, 2)
    padded = np.pad(x, ((2, 2), (0, 0)))
    expected = np.stack([sum(padded[t + 2 * j] @ w[:, :, j].T for j in range(3)) for t in range(20)])
    np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-5)


def test_predict_frames_gives_probabilities_and_matches_torch():
    torch = pytest.importorskip("torch")
    from benchmarking.train_frame_model import FrameNet

    net = FrameNet(7, width=6, dilations=(1, 2, 4)).eval()
    x = np.random.default_rng(2).normal(size=(50, 7)).astype(np.float32)
    p = frame_model.predict_frames(x, net.export())
    np.testing.assert_allclose(p.sum(axis=1), 1, rtol=1e-5)
    with torch.no_grad():
        expected = torch.softmax(net(torch.from_numpy(x.T[None]))[0].T, dim=1).numpy()
    np.testing.assert_allclose(p, expected, atol=1e-5)


def test_peak_features_are_missing_without_a_model_and_read_nearby_frames():
    times = np.array([0.5, 1.0, 1.5])
    assert np.isnan(frame_model.peak_features(times, None)).all()
    probs = np.tile([0.9, 0.05, 0.05], (200, 1))
    probs[102] = [0.1, 0.8, 0.1]  # 20 ms after the second candidate
    features = frame_model.peak_features(times, probs)
    assert features.shape == (3, 7)
    assert features[1, 0] == pytest.approx(0.8)
    assert features[0, 0] == pytest.approx(0.05)
    assert features[1, 2] > 0 > features[0, 2] - 1e-9


def test_s1_frame_peaks_marks_the_maximum_of_each_run_above_threshold():
    probs = np.zeros((12, 3))
    probs[:, 1] = [0.1, 0.4, 0.9, 0.5, 0.1, 0.1, 0.6, 0.7, 0.2, 0.1, 0.1, 0.35]
    np.testing.assert_array_equal(frame_model.s1_frame_peaks(probs, 0.3), [2, 7, 11])
    assert len(frame_model.s1_frame_peaks(probs, 0.95)) == 0
