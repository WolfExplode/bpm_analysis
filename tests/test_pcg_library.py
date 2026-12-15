import wave

import numpy as np
from scipy.io import savemat

from benchmarking.adapters import pcg_library as lib


def test_circor_holdout_excludes_other_sites_of_training_subjects(monkeypatch):
    # Reproduce the split order to put another site of the first subject beyond the cutoff.
    import random

    order = list(range(1002))
    random.Random(0).shuffle(order)
    files = [(f"{i}_AV.wav", f"{i}.tsv") for i in range(1002)]
    files[order[1000]] = (f"{order[0]}_MV.wav", "other_site.tsv")
    monkeypatch.setattr(lib.circor, "collect_recordings", lambda root: files.copy())
    train, held_out = lib.circor.split_recordings("unused")
    assert len(train) == 1000
    assert held_out == [files[order[1001]]]


def test_challenge_ignores_noise_and_truncated_sounds(tmp_path):
    mat = tmp_path / "annotations.mat"
    rows = [(1, "S1"), (201, "systole"), (501, "S2"), (651, "(N"),
            (951, "N)"), (1001, "S1"), (1201, "systole"), (1501, "S1")]
    savemat(mat, {"state_ans": np.array(rows, dtype=object)})
    spans = lib.challenge_spans(mat)
    assert lib.s1_centers(spans) == [0.05, 0.55]
    assert lib.circor.labeled_windows(spans) == [(0, 0.25), (0.5, 0.75)]


def test_pascal_keeps_leading_s2_and_rejects_invalid_rows(tmp_path):
    (tmp_path / "set_b").mkdir()
    for key in "abc":
        with wave.open(str(tmp_path / "set_b" / f"normal__{key}.wav"), "wb") as wav:
            wav.setparams((1, 2, 4000, 0, "NONE", ""))
            wav.writeframes(bytes(8000))
    (tmp_path / "set_a_timing.csv").write_text("fname,cycle,sound,location\n")
    (tmp_path / "Btraining_normal_seg.csv").write_text(
        ",S1,S2,S1\na.aiff,,100,1000\nb.aiff,100,5000,\nc.aiff,100,50,200\n")
    assert [labels for _, _, labels in lib.pascal(tmp_path)] == [[0.25], [], []]


def test_ablation_restores_evidence_and_counts_no_output(tmp_path, monkeypatch):
    wav = tmp_path / "test.wav"
    wav.touch()
    original = lib.sound_classifier.recording_evidence

    def predict(*args):
        if lib.sound_classifier.recording_evidence is original:
            return [0.1, 1.0, 1.9], []
        return None

    monkeypatch.setattr(lib.circor, "predict_centers", predict)
    row = lib.score(("test", wav, [1.0]), [(0.5, 1.5)])
    assert row["off"][0.1]["fn"] == 1
    assert row["on"][0.1] == dict(tp=1, fp=0, fn=0, flip=0)
