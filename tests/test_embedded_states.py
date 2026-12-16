import numpy as np
import pytest

from research import embedded_states as model


def test_encode_retains_exact_probabilities_and_normalizes_hidden_frames(monkeypatch):
    w = dict(
        in_w=np.eye(3, dtype=np.float32)[:, :, None],
        in_b=np.zeros(3),
        out_w=np.eye(3, dtype=np.float32)[:, :, None],
        out_b=np.zeros(3),
        dilations=[],
    )
    monkeypatch.setattr(model.base, "load", lambda name: w)
    spec = np.array([[0, 2, -1], [3, -2, 4], [0, 0, 0]], np.float32)
    x = model.encode(spec)
    hidden = np.maximum(0, spec)
    p = np.exp(hidden - hidden.max(axis=1, keepdims=True))
    np.testing.assert_array_equal(x[:, :6], model.temporal.features(p / p.sum(axis=1, keepdims=True)))
    np.testing.assert_allclose(x[:, 6:], hidden / np.sqrt((hidden**2).mean(axis=1, keepdims=True) + 1e-6))


def test_control_masks_only_hidden_channels_without_mutating_input(monkeypatch):
    monkeypatch.setattr(model, "load", lambda name: None)
    monkeypatch.setattr(model.fm, "predict_frames", lambda x, w: x)
    x = np.ones((10, 54), np.float32)
    control = model.refine(x, "masked")
    np.testing.assert_array_equal(control[:, 6:], 0)
    np.testing.assert_array_equal(control[:, :6], 1)
    np.testing.assert_array_equal(model.refine(x), 1)


def test_embeddings_match_torch_projection_input():
    torch = pytest.importorskip("torch")
    from training.train_frame_model import FrameNet

    net = FrameNet(5, width=8, dilations=(1, 2, 4)).eval()
    spec = np.random.default_rng(1).normal(size=(128, 5)).astype(np.float32)
    captured = []
    net.out.register_forward_pre_hook(lambda layer, args: captured.append(args[0][0].T.numpy()))
    with torch.no_grad():
        probs = net(torch.from_numpy(spec.T[None]))[0].T.softmax(dim=1).numpy()
    w = net.export()
    hidden = model.fm.frame_embeddings(spec, w)
    np.testing.assert_allclose(hidden, captured[0], atol=1e-6)
    np.testing.assert_allclose(model.fm.frame_probabilities_from_embeddings(hidden, w), probs, atol=1e-6)


def test_empty_audio(monkeypatch):
    monkeypatch.setattr(model.state, "spectrum", lambda wav: np.empty((0, 0)))
    assert model.analyze("empty.wav") == []
