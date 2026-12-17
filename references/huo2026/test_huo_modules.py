"""Unit tests for references/huo2026/huo_tracker modules."""

from __future__ import annotations

import numpy as np
import pytest

from references.huo2026.huo_tracker import (
    FS_HZ,
    AdaptiveCorrelationFilter,
    HuoConfig,
    TemporalKalmanFilter,
    extract_seed_states,
    mks_intersections,
    mks_progressive,
    mks_sequences,
    preprocess_pcg,
    preset_configs,
    refine_boundary,
    segment_recording,
    track_sound,
)


def _synth_burst(length: int, center: float, freq_hz: float = 45.0, width_ms: float = 18.0, amp: float = 1.0) -> np.ndarray:
    t = (np.arange(length, dtype=float) - center) / FS_HZ
    env = np.exp(-0.5 * (t / (width_ms / 1000.0)) ** 2)
    return amp * env * np.cos(2.0 * np.pi * freq_hz * t)


def _synth_pcg(beat_times_sec: list[float], duration_sec: float, noise_std: float = 0.02, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = round(duration_sec * FS_HZ)
    sig = rng.normal(0.0, noise_std, size=n)
    for t_s1 in beat_times_sec:
        sig += _synth_burst(n, t_s1 * FS_HZ, freq_hz=42.0, width_ms=16.0, amp=4.0)
        t_s2 = t_s1 + 0.30
        if t_s2 < duration_sec - 0.1:
            sig += _synth_burst(n, t_s2 * FS_HZ, freq_hz=68.0, width_ms=11.0, amp=2.8)
    return sig


# ---------------------------------------------------------------------------
# signal.py
# ---------------------------------------------------------------------------


def test_preprocess_resamples_and_normalizes():
    t = np.arange(4000) / 4000.0
    audio_4k = 3.0 * np.sin(2.0 * np.pi * 50.0 * t) + 1.5
    sig = preprocess_pcg(audio_4k, 4000)
    assert len(sig) == FS_HZ
    np.testing.assert_allclose(sig.mean(), 0.0, atol=1e-6)
    np.testing.assert_allclose(sig.std(), 1.0, atol=1e-6)


def test_preprocess_stereo_to_mono():
    t = np.arange(FS_HZ) / FS_HZ
    mono = np.sin(2.0 * np.pi * 40.0 * t)
    stereo = np.column_stack([mono, mono])
    out = preprocess_pcg(stereo, FS_HZ)
    assert out.ndim == 1 and len(out) == FS_HZ


def test_extract_seed_states_consistent_polarity():
    n = 4000
    sig = np.zeros(n)
    # Seed 1: strong negative valley at 400, slightly smaller positive peak at 410
    sig[400] = -5.0
    sig[410] = 4.5
    # Seed 2: slightly larger positive peak at 2410, strong negative valley at 2400
    sig[2400] = -4.8
    sig[2410] = 4.9
    states, pol = extract_seed_states(sig, [(0.15, 0.25), (1.15, 1.25)], consistent_polarity=True)
    assert pol == "valley"
    assert states[0, 0] == 400.0
    assert states[1, 0] == 2400.0


# ---------------------------------------------------------------------------
# mks.py
# ---------------------------------------------------------------------------


def test_mks_progressive_monotone_increasing():
    x = np.linspace(0.0, 10.0, 31)
    uf, ub = mks_sequences(x)
    np.testing.assert_array_equal(uf, mks_progressive(x))
    assert uf[0] == 0.0
    assert uf[-1] > 5.0
    assert ub[-1] == 0.0


def test_mks_detects_abrupt_step_change():
    x = np.concatenate([np.zeros(15), np.ones(16) * 5.0])
    # Tiny jitter so ties don't flatten rank ordering
    rng = np.random.default_rng(7)
    x = x + rng.normal(0.0, 0.01, size=len(x))
    hits = mks_intersections(x)
    assert hits, "Expected MKS intersection near the step change"
    mean_hit = sum(hits) / len(hits)
    assert 11.0 <= mean_hit <= 19.0


def test_mks_constant_signal_returns_nominal():
    sig = np.ones(200)
    assert refine_boundary(sig, 100.0, 15) == 100.0


def test_mks_matches_paper_figure_7b_on_a0001():
    """Verify MKS reproduces Huo et al. (2026) Section 2.3.2 / Fig. 7(b) on PhysioNet a0001."""
    from benchmarking.datasets import PHYSIONET_2016

    wav = PHYSIONET_2016 / "training-a" / "a0001.wav"
    if not wav.exists():
        pytest.skip("PhysioNet 2016 dataset not available locally")
    import soundfile as sf

    audio, sr = sf.read(wav)
    sig = preprocess_pcg(audio, sr)
    # First S2 offset in a0001 is at 0.8390 s; paper reports 3 intersections -> mean 0.8405 s
    refined = refine_boundary(sig, round(0.839 * FS_HZ), 15) / FS_HZ
    assert abs(refined - 0.8405) <= 0.001  # within 1 ms (2 samples) of published value


# ---------------------------------------------------------------------------
# correlation_filter.py
# ---------------------------------------------------------------------------


def test_correlation_filter_localizes_shifted_target():
    beats = [0.5, 1.3, 2.1]
    sig = _synth_pcg(beats, 3.0, noise_std=0.01)
    cfg = HuoConfig()
    flt = AdaptiveCorrelationFilter(sig, [0.5 * FS_HZ, 1.3 * FS_HZ], cfg)
    # Predict 12 ms late (within +/-25 ms local search)
    ref, conf, ext = flt.search(sig, 2.112 * FS_HZ)
    assert abs(ref / FS_HZ - 2.1) <= 0.002
    assert conf >= 0.92
    assert not ext


def test_correlation_filter_triggers_extended_recovery():
    beats = [0.5, 1.3, 2.1]
    sig = _synth_pcg(beats, 3.0, noise_std=0.01)
    cfg = HuoConfig(local_search_ms=25.0, extension_ms=10.0)
    flt = AdaptiveCorrelationFilter(sig, [0.5 * FS_HZ, 1.3 * FS_HZ], cfg)
    # Predict 30 ms late (outside +/-25 ms local, inside +/-35 ms extended)
    ref, conf, ext = flt.search(sig, 2.130 * FS_HZ)
    assert ext is True
    assert abs(ref / FS_HZ - 2.1) <= 0.002
    assert conf >= 0.90


# ---------------------------------------------------------------------------
# kalman.py
# ---------------------------------------------------------------------------


def test_kalman_covariance_stays_symmetric_psd():
    seeds = np.array([[1000.0, 100.0, 100.0], [2600.0, 105.0, 95.0]])
    kf = TemporalKalmanFilter(seeds, HuoConfig())
    for k in range(1, 15):
        prior, p_prior = kf.predict()
        meas = np.array([prior[0] + 5.0, prior[0] - 102.0, prior[0] + 98.0])
        kf.update(prior, p_prior, meas)
        np.testing.assert_allclose(kf.p, kf.p.T, atol=1e-10)
        eigvals = np.linalg.eigvalsh(kf.p)
        assert np.all(eigvals > 0.0)


# ---------------------------------------------------------------------------
# End-to-end tracker.py
# ---------------------------------------------------------------------------


def test_track_sound_steady_synthetic_pcg():
    beats = [0.4 + i * 0.80 for i in range(12)]
    sig = _synth_pcg(beats, 10.5, noise_std=0.02)
    seeds = [(beats[0] - 0.05, beats[0] + 0.05), (beats[1] - 0.05, beats[1] + 0.05)]
    events = track_sound(sig, seeds, HuoConfig())
    assert len(events) >= len(beats) - 2
    for pred, gt in zip(events, beats[2:]):
        assert abs(pred.ref_sec - gt) <= 0.005
        assert pred.onset_sec < pred.ref_sec < pred.offset_sec


def test_track_sound_gradual_hr_ramp():
    # Gradual acceleration: RR shortens by 10 ms per beat (well within +/-35 ms window)
    beats = [0.4]
    rr = 0.85
    for _ in range(10):
        beats.append(beats[-1] + rr)
        rr -= 0.010
    sig = _synth_pcg(beats, beats[-1] + 0.5, noise_std=0.02)
    seeds = [(beats[0] - 0.05, beats[0] + 0.05), (beats[1] - 0.05, beats[1] + 0.05)]
    events = track_sound(sig, seeds, HuoConfig(period_mode="last"))
    for pred, gt in zip(events, beats[2:]):
        assert abs(pred.ref_sec - gt) <= 0.015


def test_segment_recording_returns_both_s1_and_s2():
    beats = [0.4 + i * 0.80 for i in range(8)]
    sig = _synth_pcg(beats, 7.2, noise_std=0.02)
    s1_seeds = [(beats[0] - 0.05, beats[0] + 0.05), (beats[1] - 0.05, beats[1] + 0.05)]
    s2_seeds = [(beats[0] + 0.26, beats[0] + 0.34), (beats[1] + 0.26, beats[1] + 0.34)]
    res = segment_recording(sig, FS_HZ, s1_seeds, s2_seeds)
    assert len(res["S1"]) >= 6
    assert len(res["S2"]) >= 6


def test_presets_construct_cleanly():
    presets = preset_configs()
    assert "huo_faithful" in presets
    assert "ablation_no_kalman" in presets
    assert "steelman_150ms" in presets


def test_response_peak_recovers_target_beyond_search_window():
    beats = [0.5, 1.3, 2.1]
    sig = _synth_pcg(beats, 3.0, noise_std=0.01)
    cfg = HuoConfig(localize="response_peak", local_search_ms=2.0, extension_ms=0.0)
    flt = AdaptiveCorrelationFilter(sig, [0.5 * FS_HZ, 1.3 * FS_HZ], cfg)
    # Truth is 8 ms beyond the +/-2 ms window (under half a 42 Hz cycle); the response peak
    # points back to it. Beyond half a cycle it can lock onto a sidelobe instead.
    ref, _, _ = flt.search(sig, 2.110 * FS_HZ)
    assert abs(ref / FS_HZ - 2.1) <= 0.001


# ---------------------------------------------------------------------------
# benchmark.py oracles and label cleaning
# ---------------------------------------------------------------------------


def test_clamping_oracle_reacquires_after_rate_change():
    from references.huo2026.benchmark import run_causal_oracle

    # RR steps from 1.00 s to 0.95 s: the first post-seed event is 50 ms outside +/-35 ms.
    centers = [0.5, 1.5] + [1.5 + 0.95 * i for i in range(1, 12)]
    labels = [(c - 0.05, c + 0.05) for c in centers]
    coast = run_causal_oracle(labels, 0.035, "last", clamp=False)
    clamp = run_causal_oracle(labels, 0.035, "last", clamp=True)

    def hits(preds):
        return sum(any(abs((a + b) / 2 - c) <= 0.001 for a, b in preds) for c in centers[2:])

    assert hits(clamp) > hits(coast)
    assert hits(clamp) >= len(centers) - 6


def test_clean_labels_drops_leading_fragments_only():
    from references.huo2026.benchmark import clean_labels

    labels = [(0.0, 0.019), (0.84, 0.96), (1.74, 1.75), (2.64, 2.72)]
    assert clean_labels(labels) == labels[1:]
