import numpy as np
import pytest

from research import state_baseline as state


def test_frame_runs_cover_every_frame_without_forcing_pairs():
    timeline = state.states(np.eye(3)[[2, 0, 2, 2, 1, 1, 1, 0, 1]])
    assert timeline == [(0, 1, "S2"), (1, 2, "other"), (2, 4, "S2"), (4, 7, "S1"), (7, 8, "other"), (8, 9, "S1")]
    first, second = state.centers(timeline)
    np.testing.assert_allclose(first, [0.05, 0.08])
    np.testing.assert_allclose(second, [0, 0.025])


def test_argmax_needs_no_absolute_threshold():
    assert state.states(np.array([[0.3, 0.4, 0.3]])) == [(0, 1, "S1")]


def test_empty_and_background_have_no_events():
    assert state.states(np.empty((0, 3))) == []
    assert all(not len(events) for events in state.centers(state.states(np.eye(3)[[0, 0]])))
    with pytest.raises(ValueError):
        state.states(np.zeros((5, 2)))


def test_audio_entry_point_uses_only_preprocessing_and_frame_probabilities(monkeypatch):
    from pcg.engine import audio_preprocessing

    audio = np.zeros(60)
    monkeypatch.setattr(
        audio_preprocessing, "preprocess_audio", lambda *args: (None, 600, None, None, None, None, audio)
    )
    weights = object()

    def predict(spec, model):
        assert model is weights
        assert len(spec) == 10
        return np.eye(3)[[1] * 10]

    monkeypatch.setattr(state.fm, "predict_frames", predict)
    assert state.analyze("example.wav", weights) == [(0, 10, "S1")]
