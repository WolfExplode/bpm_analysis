"""Engine defaults, grouped by purpose and flattened for saved analyses and overrides.

Keep this file self-contained. The workspace also loads it directly from disk
when checking whether an analysis is still current.
"""
import logging

# Start here for routine detection tuning. See research/reports/sensitivity.md.
# These are merged into the complete configuration saved with each analysis.
TUNING_PARAMS = {
    # Signal and candidate extraction
    "preprocess_bandpass_low_hz": 30.0,  # Raising this can attenuate S1.
    "inverse_band_taper_high_hz": 600.0,  # Start of the HF passband for noise subtraction.
    "envelope_smooth_window_ms": 40,
    "min_peak_distance_sec": 0.1,
    "peak_prominence_quantile": 0.50,  # Higher values reject more envelope peaks.
    "peak_refine_window_ms": 150,  # Width of the peak centering window.

    # Preliminary S1 decisions
    "pass1_pairing_confidence_threshold": 0.7,  # Anchor pairs for the BPM prior.
    "pairing_confidence_threshold": 0.50,
    "lone_s1_confidence_threshold": 0.50,
    "interval_zero_crossing_fraction": 0.2,  # Allowed relative timing error before a pair is penalized.

    # Expected S1-to-S2 interval and state boundaries
    "s1_s2_expected_weissler_ref_et_ms": 320,  # Nominal interval at 60 BPM.
    "s1_s2_expected_weissler_slope_ms_per_bpm": 1.26,  # Milliseconds shorter per additional BPM.
    "sound_nominal_sec": 0.080,
    "sound_max_sec": 0.120,  # Also sets the edge search window for each sound.

    # HF noise repair
    "noise_segment_gate_min_amplitude": 0.03,
    "noise_segment_merge_gap_ms": 500.0,
    "noise_segment_expand_ms": 100.0,
}

MODEL_PARAMS = {
    "enable_s1_classifier": True,  # Refine native S1 anchors using sound shape and local rhythm.
    "s1_frame_candidate_threshold": 0.36,  # Frame-model P(S1) at which a beat with no envelope candidate becomes one (1 = off).
    "s1_frame_evidence_weight": 1.0,  # Multiple of the frame model's S1 log odds added to each candidate's classifier score.
    "s1_frame_evidence_clip": 1.0,  # Limit on the frame model's S1 log odds before weighting, so the rhythm cost can still outvote it.
    "s2_template_refine": False,  # Re-pick each cycle's S2 by similarity to the recording's median S2 envelope shape.
    "s2_template_fill": False,  # Also give S2-less cycles the best candidate that resembles the template.
    "s2_template_half_sec": 0.09,  # Half-width of the envelope window compared with the template.
    "s2_template_min_similarity": 0.65,  # Correlation a candidate needs with the S2 template.
    "s2_template_margin": 0.25,  # Similarity advantage a candidate needs over the current S2 to replace it.
}

# Pass 3 consults these only if the learned classifier did not supply the phase.
FALLBACK_PARAMS = {
    "pass3_global_phase_bpm_ceiling": 125.0,
    "pass3_interval_phase_relabel": True,
    "pass3_phase_skip_penalty": 0.4,  # Cost of dropping a sound.
    "pass3_phase_stick_margin": 0.5,  # Reward for keeping the preliminary label.
}

METRIC_PARAMS = {
    "hrv_window_size_beats": 40,             # Sliding window size (in beats) for HRV calculation.
    "hrv_step_size_beats": 5,                # How many beats the HRV window moves in each step.
    "enable_hrv_frequency_domain": True,     # If True, compute Lomb-Scargle LF/HF and optional global VLF/LF/HF.
    "hrv_global_min_duration_sec": 300.0,    # Only compute global spectrum when recording duration >= this (5 min).
    "contractility_average_window_sec": 1.0, # Time to average S1/S2 contractility (the contractility trace): long-term (contractility vs BPM), short-term (S1 vs inhale/exhale)
}

ADVANCED_PARAMS = {
    # Preprocessing and envelope extraction
    "analysis_start_sec": 0.0,    # Discard this many seconds from the start of the recording before any processing (e.g. skip a noisy lead-in). 0 = use the full file.

    # Main preprocessing: target sample rate and bandpass (single wide band before envelope); typical PCG range for S1/S2.
    "preprocess_target_sample_rate": 600,   # Resample to this Hz for analysis; lower = faster, less detail.
    "preprocess_force_gc": False,           # Force a full gc.collect() after freeing HF buffers. Off: ~28% faster in batch; on only for memory-tight single-file runs.
    "preprocess_bandpass_high_hz": 290.0,
    "preprocess_bandpass_order": 2,       # Butterworth order; higher order not yet validated for this pipeline.

    "enable_hum_removal": True,           # Detect and notch narrow low-frequency hums if present
    "hum_psd_window_sec": 4.0,            # PSD window length (seconds) for hum detection
    "hum_min_freq_hz": 40.0,              # Min frequency of narrow-band hum to consider
    "hum_max_freq_hz": 100.0,             # Max frequency of narrow-band hum to consider
    "hum_min_prominence_db": 8.0,         # Minimum prominence (dB) above local median to trigger notch
    "hum_min_prominence_over_second_db": 3.0,  # Gap over next peak before trusting detection
    "hum_notch_q": 35.0,                  # Q factor, Higher = narrower notch (try 35-40 for sharp hums)
    # Skip hum detection/notch when duration exceeds this (minutes). Saves cost on very long files; set None to always attempt hum removal when enabled.
    "hum_removal_skip_if_longer_than_min": 30.0,

    # Inverse-band (HF noise envelope): load + FIR taper + Hilbert at this Hz, then resample to preprocess_target_sample_rate.
    # Much faster / lower RAM than full native (~44.1 kHz) on long files. Must exceed ~2× the HF taper top; clamped in code.
    # Set to None or 0 to load at the file's native sample rate (slowest, highest CPU/RAM).
    "inverse_band_working_sample_rate": 4000,
    # FIR magnitude taper for the HF-only path: stopband below low_hz, ramp low_hz→high_hz, passband above high_hz (linear firls).
    "inverse_band_taper_low_hz": 300.0,

    # HF noise strip (inverse-band envelope): gate + merge / min-duration / pad.
    # Higher noise_segment_gate_quantile or noise_segment_gate_min_amplitude → fewer samples exceed the gate → fewer noisy regions.
    "noise_segment_gate_quantile": 0.90,    # File-local quantile of HF envelope; only at/above this level can count as noisy (was 0.85 hardcoded).
    "noise_segment_min_duration_ms": 20.0,  # Drop shorter noisy blips after merge.
    # If merged+expanded HF-noise intervals cover more than this fraction of the file, discard all segments (unreliable gate: clipping, overload, low Nyquist).
    "noise_segment_max_coverage": 0.40,

    # Peak and trough detection
    "trough_prominence_quantile": 0.3,   # How much a dip must stand out to be considered a 'trough'.

    # Peak position refinement within peak_refine_window_ms.
    "peak_refine_max_shift_ms": 40,      # Cap shift so noisy envelope cannot pull peak more than this (ms).
    "peak_refine_super_gaussian_n": 5,   # Super-Gaussian exponent (flat top); higher = more flat top.

    # Dynamic noise floor
    "noise_floor_quantile": 0.30,        # Rolling trough quantile used to estimate the candidate height floor.
    "noise_window_sec": 2.5,               # I Adjusted This✔ Rolling window in seconds. smaller means more sensitive to noise.
    "trough_rejection_multiplier": 6.0, # I Adjusted This✔ A trough N-times higher than the draft noise floor is rejected.

    # Pairing and confidence
    "s1_s2_interval_cap_sec": 0.4,             # The absolute maximum time (seconds) allowed between S1 and S2.
    "min_s1_s2_interval_sec": 0.10,            # Absolute minimum (100ms)
    "min_s1_s2_interval_rr_fraction": 0.23,    # Or 23% of total RR interval
    # Relative minimum for gap diagnostics and absolute floor for Pass 3.
    "min_diastole_nominal_frac": 0.35,         # Diastole can be this fraction of its nominal before flagged as too short. Lower → more tolerant of compressed diastoles (conservative). Higher → flag earlier (aggressive).
    "min_diastole_sec": 0.08,                  # Absolute floor (seconds) for diastole regardless of BPM. Prevents near-zero diastoles at very high heart rates.
    # Both sounds share duration bounds.
    "sound_min_sec": 0.030,
    "noise_prominence_threshold": 0.35,   # Peaks below this ratio are "suspect noise"
    "enable_lookahead_skipping": True,    # Enable/disable lookahead skipping

    # Physiology-Based Confidence Adjustment
    "stability_history_window": 20,         # Number of recent beats used to determine rhythm stability.
    "stability_strength": 0.30,  # Pairing success scales confidence from 1 - strength to 1 + strength.
    "recovery_phase_stability_floor": 0.90,  # Minimum stability multiplier during recovery.
    "forward_look_drop_threshold": 0.4,     # Penalize plausible following peaks below 40% of S2.
    "forward_look_max_penalty": 0.4,        # Max penalty for this scenario
    "pairing_rr_penalty_max": 0.25,         # Multiplicative penalty for RR mismatch vs 60/BPM when evaluating an S1→S2 (systole) pair.
    # Contractility: S1/S2 prominence ratio. Expected from history (past N pairs) or BPM power-curve fallback.
    "use_pair_history": True,  # Estimate both timing and prominence from recent pairs when available.
    "contractility_expected_history_count": 8,   # Number of past S1/S2 ratios to average.
    "contractility_pair_rate_window_sec": 5.0,    # Pair rate in this window blends history vs BPM: 100% pairs → use history; lower → blend toward BPM.
    # BPM fallback: power curve expected_ratio = low + (high - low) * ((BPM - bpm_min) / (bpm_max - bpm_min)) ** exponent.
    "contractility_bpm_min": 60,                 # BPM at which ratio = low_ratio.
    "contractility_bpm_max": 200,                # BPM at which ratio = high_ratio.
    "contractility_low_ratio": 0.9,              # Expected S1/S2 at bpm_min (rest).
    "contractility_high_ratio": 3.5,             # Expected S1/S2 at bpm_max (high exertion).
    "contractility_power_exponent": 0.6,         # <1: steep rise at low BPM then flatter (contractility kicks in early).
    # Asymmetric deviation-based curve: L2=(1-r_low), L1=(1-a_low), R1=(1+a_high), R2=(1+r_high) × expected.
    "contractility_zero_crossing_low": 0.3,       # Left zero-crossing: L1 = expected × (1 - this).
    "contractility_zero_crossing_high": 0.4,      # Right zero-crossing: R1 = expected × (1 + this).
    "contractility_penalty_ramp_fraction_low": 1.3,   # Left ramp end: L2 = expected × (1 - this); penalty max at L2.
    "contractility_penalty_ramp_fraction_high": 2.5,  # Right ramp end: R2 = expected × (1 + this); penalty max at R2.
    "contractility_boost_max": 0.2,              # Max multiplicative boost at expected: confidence *= (1 + boost).
    "contractility_penalty_max": 0.5,             # Max multiplicative penalty when far outside band.
    "recovery_phase_duration_sec": 120,      # Duration (seconds) of the high-contractility state after peak BPM.
    "recovery_phase_min_peak_bpm": 110,      # Only enable recovery-phase adjust if pass 1 peak BPM >= this (avoids activating when BPM stays low).
    "s1_min_prominence_ratio": 0.4,  # Minimum fraction of recent reference prominence for paired and lone S1.

    # V-Shaped Interval: boost near expected, penalty outside
    # Linear boost from 0 at expected±zero_crossing to max at expected; linear penalty outside that band.
    "interval_v_penalty_max": 0.75,              # Max penalty (multiplicative) at ramp ends.
    "interval_v_boost_max": 0.6,                # Max boost at expected: confidence *= (1 + boost). 0 at zero-crossing boundaries.
    "interval_v_short_ramp_end_fraction": 0.4,  # Left: below this fraction of expected → hard reject; ramp from here up to left zero-crossing.
    "interval_v_long_ramp_end_fraction": 2.0,   # Right: ramp from right zero-crossing to this × expected → full penalty.
    "interval_v_long_reject_fraction": 2.5,     # Right: above this × expected → hard reject.
    # Expected systole (S1→S2) from past pairs (when enabled, overrides BPM-based expected for the V-shape)
    "s1_s2_expected_history_count": 10,        # Number of past systole (S1→S2) intervals to average.

    # BPM belief and Lone S1 validation
    "min_bpm": 40,                          # Absolute minimum BPM the algorithm will consider valid.
    "max_bpm": 240,                         # Absolute maximum BPM the algorithm will consider valid.
    "bpm_belief_learning_rate": 0.05,       # EMA weight for each new beat; lower = smoother but slower to track changes.
    "bpm_belief_max_change_per_beat": 3.0,  # Speed limiter: max BPM shift allowed per beat (scaled by interval length).

    # Lone S1 Gradient Confidence Engine
    "lone_s1_rhythm_share": 0.65,  # Rhythm share in [0, 1]. Amplitude receives the remainder.
    # k consecutive noise raw peaks before current + span ≈ (k+1)×RR → score span/(k+1) vs RR.
    "lone_s1_missed_beat_tolerance_frac": 0.22,  # |span − m×RR| / (m×RR) must be ≤ this (m = k+1).
    "lone_s1_forward_s1_vs_s2_min_ratio": 1.69,  # Forward check: current peak must be at least this × the next peak's amplitude to be treated as S1 rather than S2. Tuned empirically.

    # Pass 3 noise repair
    # If enabled and HF-noise windows exist: clear state labels inside those spans and rebuild the full S1→systole→S2→diastole sequence.
    "pass3_enable_noise_repair": True,

    # State boundaries
    "pass3_state_edge_alpha": 0.03,             # Transient edge threshold as a fraction of weighted peak height (lower → wider S1/S2 regions).
    "pass3_state_edge_n_exp": 4.0,              # Super-Gaussian exponent for edge weighting (higher → harder cap at window edge). Keep ≤ peak_refine_super_gaussian_n.

    # BPM and interval estimation
    "output_smoothing_window_sec": 3,        # Time window (seconds) for smoothing the final BPM curve for display (Gaussian σ ≈ window/3; lower = less smoothing).
    "pass1_bpm_outlier_window_sec": 10.0,   # Half-window (seconds) for pass 1 BPM outlier removal: keep point if within median ± k*MAD in [t-window, t+window].
    "pass1_bpm_outlier_mad_k": 2.5,         # Number of MADs. Lower = more aggressive outlier removal.
    "pass1_bpm_global_outlier_mad_k": 5.0,    # After local pass: global median ± k*MAD. Higher = less sensitive. Set <= 0 to disable this pass.
    "pass2_instant_bpm_outlier_window_sec": 8.0,  # Half-window (seconds) for pass 2/3 instantaneous BPM: local MAD outlier removal.
    "pass2_instant_bpm_outlier_mad_k": 8,       # Local MADs for pass 2/3 instant BPM. Lower = more aggressive.
    "pass1_bpm_gaussian_frac": 0.02,        # Used to derive Gaussian smoothing sigma for pass 1 BPM curve (smaller = tighter smoothing).
    "s1_s2_outlier_window_sec": 10.0,         # Half-window (seconds) for systole (S1→S2) MAD outlier removal. Increase → less aggressive (more global context). Decrease → more aggressive (more local).
    "s1_s2_outlier_mad_k": 2,              # MAD threshold multiplier for systole (S1→S2) outlier removal. Increase → less aggressive (keeps more points). Decrease → more aggressive (flags more as outliers).
    # Hard clamps (seconds) on measured interval durations before MAD/outliers — very wide defaults = conservative (only insane values dropped).
    "phase_duration_clamp_min_sec": 0.02,  # Systole and diastole share the same outlier limits.
    "phase_duration_clamp_max_sec": 3.0,
}

ALGORITHM_PARAMS = {**TUNING_PARAMS, **ADVANCED_PARAMS, **FALLBACK_PARAMS, **METRIC_PARAMS}

DIAGNOSTIC_PARAMS = {
    # Large-gap overlays
    "pass3_calculate_large_gaps": True,
    "pass3_gap_recovery_peak_prominence_quantile_insensitive": 0.75,  # Higher = fewer peaks, more likely real S1/S2.
    "pass3_gap_recovery_peak_prominence_quantile_sensitive": 0.5,    # Lower = more peaks; used as an "anything at all here?" scan.
    "pass3_gap_recovery_height_scale": 0.85,              # Multiply dynamic noise-floor threshold (if available).
    "pass3_gap_min_prom_to_noise_floor": 6.0,             # Minimum median peak prominence relative to local noise.

    # BPM plausibility warnings
    "bpm_min_physiological": 30.0,       # BPM below this is flagged as implausible.
    "bpm_max_physiological": 220.0,      # BPM above this is flagged as implausible.
    "bpm_jump_ratio_threshold": 1.35,        # Consecutive-beat ratio (higher/lower) beyond this counts as a "jump".
    "bpm_anomaly_fraction_threshold": 0.08,  # Fraction of beats that must be jumps/out-of-range to flag failure.
    "bpm_coverage_gap_sec": 4.0,         # Longest allowed silent gap between consecutive detected beats;
                                          # also the minimum absolute trailing dropout before rule 4 fires.
    "bpm_trailing_coverage_frac": 0.9,   # Detected beats must reach at least this fraction of the recording duration.
    "bpm_min_beats_for_fraction_checks": 8,  # Below this many beats, jump/range fractions are too noisy
}

DEFAULT_PARAMS = {**MODEL_PARAMS, **ALGORITHM_PARAMS, **DIAGNOSTIC_PARAMS}


# The engine reads these per-use names so older saved values and explicit
# overrides still take precedence. New configurations store only shared controls.
_LEGACY_DEFAULTS = {
    "pass3_calculate_noisy_regions": True,  # No active reader.
    "max_diastole_nominal_frac": 2.0,  # Only used to return the historical diastole_max field.
    "s1_s2_expected_weissler_ref_bpm": 60,  # Fixed pivot. Changing it duplicates a change in ref_et_ms.
}
_SHARED = {
    "contractility_expected_use_history": "use_pair_history",
    "s1_s2_expected_use_history": "use_pair_history",
    "paired_s1_min_prominence_ratio": "s1_min_prominence_ratio",
    "lone_s1_min_prominence_ratio": "s1_min_prominence_ratio",
    "lone_s1_rhythm_weight": "lone_s1_rhythm_share",
    **{f"{sound}_{bound}_sec": f"sound_{bound}_sec"
       for sound in ("s1", "s2") for bound in ("min", "nominal", "max")},
    **{f"{phase}_duration_clamp_{bound}_sec": f"phase_duration_clamp_{bound}_sec"
       for phase in ("systole", "diastole") for bound in ("min", "max")},
}
_DERIVED = {
    "lone_s1_amplitude_weight": lambda p: 1.0 - param(p, "lone_s1_rhythm_share"),
    "stability_confidence_floor": lambda p: 1.0 - param(p, "stability_strength"),
    "stability_confidence_ceiling": lambda p: 1.0 + param(p, "stability_strength"),
    "pass3_state_s1_window_ms": lambda p: 1000 * param(p, "sound_max_sec"),
    "pass3_state_s2_window_ms": lambda p: 1000 * param(p, "sound_max_sec"),
}


def param(params: dict, key: str):
    """Resolve explicit overrides, then shared settings, then defaults. Unknown keys raise KeyError."""
    if key in params:
        return params[key]
    if key in _DERIVED:
        return _DERIVED[key](params)
    key = _SHARED.get(key, key)
    if key in _LEGACY_DEFAULTS:
        return _LEGACY_DEFAULTS[key]
    return params.get(key, DEFAULT_PARAMS[key])


# Keys already warned about — each unknown key is logged once per process, not once per file.
_warned_unknown_param_keys: set = set()


def validate_params(params: dict) -> None:
    """Warn once per process for any key in params without a default or legacy mapping.

    Catches typos and stale keys that would otherwise silently fall back to
    their hardcoded defaults in params.get("key", default) calls.
    Called at the start of run_analysis.
    """
    known = set(DEFAULT_PARAMS) | _LEGACY_DEFAULTS.keys() | _SHARED.keys() | _DERIVED.keys()
    new_unknown = set(params) - known - _warned_unknown_param_keys
    for key in sorted(new_unknown):
        logging.warning("Unknown param key %r — not in DEFAULT_PARAMS (typo or stale key?)", key)
    _warned_unknown_param_keys.update(new_unknown)
