import numpy as np

from pcg.engine import sound_classifier


def test_refinement_rebuilds_pairs_after_phase_reversal(monkeypatch):
    peaks = np.array([10, 31, 72, 94, 139, 160])
    old_first = peaks[1::2]
    old_pairs = [(31, 72), (94, 139)]
    monkeypatch.setattr(sound_classifier, "classify_sounds", lambda *args: np.array([2, -1, 3, -2, 1, -2]))
    selected, pairs, _, _ = sound_classifier.refine_s1_candidates(peaks, np.ones(181), 100, old_first, old_pairs)
    np.testing.assert_array_equal(selected, peaks[::2])
    assert pairs == [(10, 31), (72, 94), (139, 160)]


def test_packaged_model_is_gain_invariant_and_handles_clipped_envelope():
    peaks = np.arange(20, 280, 20)
    signal = np.zeros(320)
    signal[peaks[::2]] = 0.5
    signal[peaks[1::2]] = 0.1
    scores = sound_classifier.classify_sounds(peaks, signal, 100, peaks[::2])
    amplified = sound_classifier.classify_sounds(peaks, signal * 8, 100, peaks[::2])
    np.testing.assert_allclose(amplified, scores)
    assert np.isfinite(scores).all()
    assert scores[2] > scores[3]


def test_short_clip_preserves_existing_anchors():
    assert sound_classifier.refine_s1_candidates([1, 3], np.ones(5), 100, [1], []) is None


def test_rhythm_recovers_weak_beat_skips_extra_sound_and_restarts_after_gap():
    times = np.array([0, 0.5, 0.73, 1, 1.5, 2, 5, 5.5])
    scores = np.array([3, 3, 0.2, -0.4, 3, 3, 3, 3])
    selected = sound_classifier._decode_cycles(times, scores)
    np.testing.assert_array_equal(times[selected], [0, 0.5, 1, 1.5, 2, 5, 5.5])


def test_rapid_unpaired_cycles_leave_room_for_diastole():
    from pcg.engine.config import DEFAULT_PARAMS
    from pcg.engine.correction import run_pass3_correction
    from pcg.engine.defects.sequence import find_sequence_violations

    rate = 600
    # An abrupt acceleration makes a nominal S2 based on preceding RRs too late.
    anchors = np.array([100, 530, 960, 1390, 1820, 1950, 2080, 2210])
    envelope = np.ones(2500)
    envelope[anchors] = 2
    params = dict(DEFAULT_PARAMS, pass3_enable_noise_repair=False, pass3_calculate_large_gaps=False)
    final, data = run_pass3_correction(anchors, anchors, {"s1_classifier_applied": True}, envelope, rate, params)
    np.testing.assert_array_equal(final, anchors)
    assert find_sequence_violations(data["pass3_state_boundaries"]) == []


def test_frame_candidates_add_only_beats_without_an_envelope_candidate():
    rate = 600  # 6 samples per 10 ms frame
    envelope = np.zeros(1200)
    envelope[[300, 606, 900]] = 1.0
    probs = np.zeros((200, 3))
    probs[[50, 101, 150], 1] = 0.9  # near 300 (has a candidate), at 606 and at 900
    added = sound_classifier.frame_candidates(np.array([300]), envelope, rate, probs, 0.3)
    np.testing.assert_array_equal(added, [606, 900])
    assert len(sound_classifier.frame_candidates(np.array([300]), envelope, rate, probs, 1.0)) == 0
    assert len(sound_classifier.frame_candidates(np.array([300]), envelope, rate, None, 0.3)) == 0


def test_frame_evidence_is_capped_so_rhythm_can_outvote_it(monkeypatch):
    peaks = np.array([60, 120, 180, 240, 300])
    monkeypatch.setattr(sound_classifier, "classify_sounds", lambda *args: np.zeros(len(peaks)))
    probs = np.full((60, 3), 1e-6)
    probs[:, 1] = 0.999
    seen = {}

    def decode(times, scores):
        seen["scores"] = scores
        return np.ones(len(times), dtype=bool)

    monkeypatch.setattr(sound_classifier, "_decode_cycles", decode)
    sound_classifier.refine_s1_candidates(peaks, np.ones(360), 100, peaks, [], probs,
                                          evidence_weight=2.0, evidence_clip=1.0)
    np.testing.assert_allclose(seen["scores"], 2.0)

