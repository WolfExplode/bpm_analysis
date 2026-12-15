import numpy as np

from benchmarking.auricle_diagnostics import diagnostics, evidence
from benchmarking.auricle_motion import audio_features


def test_miss_stages_use_decoder_bonus_and_centering():
    row = dict(times=[2, 3, 4, 5], simplified_scores=[-1, -0.8, 2, 4],
               simplified_anchors=[4, 5], centered=[4.13, 5.02])
    stages = evidence(np.arange(1, 6), row, "simplified")
    assert stages.tolist() == ["absent", "weak", "sequence", "centering", "timeline"]


def test_normalized_features_ignore_recording_gain_and_flat_seconds():
    audio = np.random.default_rng(0).normal(size=(10, 1000))
    audio[0] = 0
    features = audio_features(audio)
    assert np.isnan(features[0]).all()
    np.testing.assert_allclose(audio_features(2 * audio), features, atol=1e-10)


def test_pairing_uses_identical_refs_and_no_model_gate():
    r = np.arange(1, 30).tolist()
    pred = [[x + 0.047 for x in r], []]
    base = dict(record="sample", length=30000, pred=pred, check=[r], flat=[4],
                activity=[[0, 3]], windows=[dict(start=0, end=30000, valid=True, r=r, bad=0)])
    row = dict(record="sample", production=pred, simplified=[pred[0][1:], []],
               frame=[50] * 3000, raw=r, noise=[[1, 2]], times=r,
               production_anchors=r, simplified_anchors=r[1:], centered=r[1:],
               production_scores=[1] * len(r), simplified_scores=[-2] + [1] * (len(r)-1))
    scores, beats = diagnostics((base, row, np.ones((30, 13)), np.ones(30)))
    results = {s["model"]: s for s in scores if s["group"] == "exercise" and s["tolerance"] == 100}
    assert results["production"]["tp"] == 28
    assert results["simplified"]["tp"] == 27
    assert results["simplified"]["weak"] == results["simplified"]["noise_miss"] == 1
    assert beats["simplified"].sum() == 1
    assert beats["bands"].shape == (28, 12)
