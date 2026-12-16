import numpy as np
import pytest

from research import unified_partial as study


def test_manual_frames_ignore_s2_placement_and_preserve_gaps():
    pytest.importorskip("torch")

    def spans(a, b):
        return [(0, 0.1, "S1"), (0.1, a, "systole"), (a, b, "S2"), (b, 0.5, "diastole"), (0.5, 0.6, "noisy")]

    y = study.frame_targets(spans(0.2, 0.3), 60, True)
    np.testing.assert_array_equal(y, study.frame_targets(spans(0.3, 0.4), 60, True))
    np.testing.assert_array_equal(y, [1] * 10 + [study.NON_S1] * 40 + [-1] * 10)
    full = study.frame_targets(spans(0.2, 0.3), 60, False)
    np.testing.assert_array_equal(np.flatnonzero(full == 2), np.arange(20, 30))


def test_only_full_labels_distinguish_s2_and_background():
    torch = pytest.importorskip("torch")

    def loss(p, label):
        return study.partial_loss(
            torch.tensor(p).log()[None, :, None], torch.tensor([[label]]), weight=torch.ones(3), ignore_index=-1
        ).item()

    for label in (1, study.NON_S1):
        assert loss([0.1, 0.2, 0.7], label) == pytest.approx(loss([0.7, 0.2, 0.1], label))
    assert loss([0.1, 0.2, 0.7], 2) == pytest.approx(-np.log(0.7))
    assert loss([0.1, 0.2, 0.7], study.NON_S1) == pytest.approx(-np.log(0.8))


def test_manual_extraction_never_builds_delay_targets(tmp_path, monkeypatch):
    path = tmp_path / "test.npz"
    np.save(path.with_suffix(".npy"), np.zeros((100, 3)))
    monkeypatch.setattr(study, "OUT", tmp_path)
    monkeypatch.setattr(study.fp, "references", lambda ref: ([], []))
    monkeypatch.setattr(study.ns, "features", lambda *args: np.ones((1, 2)))
    monkeypatch.setattr(
        study.phase,
        "training_candidates",
        lambda path, q, reference: (dict(sr=100, env=[], spec=[]), np.array([1]), q, np.array([True]), np.array([1])),
    )
    _, labels, cycle = study.extract((path, True, None))
    assert cycle is None
    np.testing.assert_array_equal(labels, [1])
