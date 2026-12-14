"""Display-only Pass 3 gap diagnostics. No cardiac states are generated here."""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, peak_prominences

from .confidence_engine import calculate_bpm_intervals
from .config import param
from .pass3_curves import _interp_piecewise_linear, phase_durations


def _detect_sensitive_peaks_in_large_gap_windows(
    audio_envelope: np.ndarray,
    sample_rate: int,
    gap_windows_samples: List[Dict[str, Any]],
    params: Dict,
    *,
    prominence_quantile: Optional[float] = None,
    height_scale_override: Optional[float] = None,
    dynamic_noise_floor_series: Optional[pd.Series] = None,
) -> np.ndarray:
    """Find peaks inside large gap windows for display."""
    if sample_rate <= 0:
        return np.asarray([], dtype=np.int64)
    env = np.asarray(audio_envelope, dtype=np.float64)
    n = int(len(env))
    if n <= 0:
        return np.asarray([], dtype=np.int64)
    if not gap_windows_samples or not isinstance(gap_windows_samples, list):
        return np.asarray([], dtype=np.int64)

    min_peak_dist_samples = int(float(param(params, "min_peak_distance_sec")) * float(sample_rate))
    min_peak_dist_samples = max(1, int(min_peak_dist_samples))

    if prominence_quantile is None:
        # No explicit quantile: fall back to the "sensitive" scan default (single source of truth).
        q = float(param(params, "pass3_gap_recovery_peak_prominence_quantile_sensitive"))
    else:
        q = float(prominence_quantile)
    q = float(np.clip(q, 0.0, 1.0))
    if height_scale_override is None:
        height_scale = float(param(params, "pass3_gap_recovery_height_scale"))
    else:
        height_scale = float(height_scale_override)
    height_scale = float(np.clip(height_scale, 0.0, 1.0))

    nf = None
    if dynamic_noise_floor_series is not None and isinstance(dynamic_noise_floor_series, pd.Series):
        try:
            nf_arr = dynamic_noise_floor_series.to_numpy(dtype=np.float64, copy=False)
            if len(nf_arr) == n:
                nf = nf_arr
        except Exception:
            nf = None

    out: List[int] = []
    for w in gap_windows_samples:
        if not isinstance(w, dict):
            continue
        try:
            lo = int(w.get("start_sample", -1))
            hi = int(w.get("end_sample", -1))
        except Exception:
            continue
        lo = int(max(0, min(lo, n)))
        hi = int(max(0, min(hi, n)))
        if hi <= lo + 3:
            continue

        seg = env[lo:hi]
        if seg.size < 4:
            continue

        # Prominence bar is the segment's own quantile (local adaptivity). This is
        # deliberately permissive: faint-but-real beats in a diminished stretch only
        # stand out *locally*, so a whole-recording bar would miss them. The job of
        # rejecting isolated silent-pause ripple is NOT done here — it's done at the
        # gap-decision level (see _gap_peaks_form_rhythmic_train), which requires the
        # detected peaks to form a regular train at the local heart rate.
        try:
            prom_thresh = float(np.quantile(seg, q))
        except Exception:
            prom_thresh = 0.0
        if not np.isfinite(prom_thresh) or prom_thresh < 0:
            prom_thresh = 0.0

        height = None
        if nf is not None:
            ht = nf[lo:hi] * height_scale
            height = ht

        try:
            pk, _ = find_peaks(
                seg,
                height=height,
                prominence=prom_thresh,
                distance=min_peak_dist_samples,
            )
        except Exception:
            continue
        if pk is None or len(pk) == 0:
            continue
        out.extend((lo + np.asarray(pk, dtype=np.int64)).tolist())

    if not out:
        return np.asarray([], dtype=np.int64)
    # Unique + sorted
    out_arr = np.asarray(sorted(set(int(x) for x in out if 0 <= int(x) < n)), dtype=np.int64)
    return out_arr


def _pass3_find_gap_windows(
    state_boundaries: List[Tuple],
    n_samples: int,
    bpm_prior_raster: Tuple[np.ndarray, np.ndarray],
    fallback_bpm: float,
    sample_rate: int,
    params: Dict,
    audio_envelope: np.ndarray,
    *,
    measured_systole_t: Optional[np.ndarray] = None,
    measured_systole_dur: Optional[np.ndarray] = None,
    measured_diastole_t: Optional[np.ndarray] = None,
    measured_diastole_dur: Optional[np.ndarray] = None,
    dynamic_noise_floor_series: Optional[pd.Series] = None,
    quiet_windows_out: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """
    Identify candidate gap windows from state_boundaries using the richer extra-cycle
    width test and quiet/sensitive-peak prefix trim. Does NOT mutate state_labels.
    Returned dict keys per window:
      start_sample            — trimmed gap_region_lo (after quiet prefix trim)
      end_sample              — gap_region_hi (= source segment end, before trim)
      source_seg_start        — original segment start (a0)
      source_seg_end          — original segment end (a1)
      segment_name            — phase name
      segment_duration_sec    — wall duration of original segment
      gap_region_duration_sec — wall duration of trimmed window
      bpm_at_mid              — BPM at segment midpoint
      cyc0_samples            — nominal cycle length in samples
      n_sensitive_peaks       — sensitive peaks inside trimmed window
      first_sensitive_peak_sample
      s1_right                — meta["s1_next"] if present
    """
    if n_samples <= 0 or sample_rate <= 0:
        return []

    t_r, bpm_r = bpm_prior_raster
    t_r = np.asarray(t_r, dtype=np.float64)
    bpm_r = np.asarray(bpm_r, dtype=np.float64)
    if len(t_r) < 2 or len(t_r) != len(bpm_r):
        return []

    SR = float(sample_rate)
    MAX_SCALE = 0.30  # must match _pass3_rebuild_unknown_runs
    _q_sens = float(param(params, "pass3_gap_recovery_peak_prominence_quantile_sensitive"))

    # Noise-floor gate: a candidate gap is only real if its detected peaks tower over
    # the LOCAL noise. Real beats (even faint ones) sit ~16-110x the dynamic noise
    # floor; isolated silent-pause ripple sits ~2-3x. A whole-recording or
    # genuine-beat-relative threshold can't separate these (faint beats and ripple
    # overlap in absolute prominence across files of different loudness), but the
    # ratio to the local noise floor does — it self-normalizes per region.
    _env_arr = np.asarray(audio_envelope, dtype=np.float64)
    _min_prom_floor = float(param(params, "pass3_gap_min_prom_to_noise_floor"))
    _nf_arr: Optional[np.ndarray] = None
    if dynamic_noise_floor_series is not None and isinstance(dynamic_noise_floor_series, pd.Series):
        try:
            _nf_tmp = dynamic_noise_floor_series.to_numpy(dtype=np.float64, copy=False)
            if len(_nf_tmp) == len(_env_arr):
                _nf_arr = _nf_tmp
        except Exception:
            _nf_arr = None

    def _peaks_clear_noise_floor(peaks: np.ndarray) -> bool:
        """True if the peaks' median prominence is >= _min_prom_floor x local noise floor.
        Conservatively returns True when the gate can't be evaluated (no floor / disabled)."""
        if _min_prom_floor <= 0 or _nf_arr is None or peaks is None or len(peaks) == 0:
            return True
        try:
            proms = peak_prominences(_env_arr, peaks)[0]
            floors = _nf_arr[peaks]
            ok = floors > 0
            if not np.any(ok):
                return True
            ratio = proms[ok] / floors[ok]
            return bool(np.nanmedian(ratio) >= _min_prom_floor)
        except Exception:
            return True

    def _bpm_at_sample(ix: int) -> float:
        t = float(ix) / SR
        v = _interp_piecewise_linear(t, t_r, bpm_r)
        if v is None:
            return float(fallback_bpm)
        if not np.isfinite(v) or v <= 0:
            return float(fallback_bpm)
        return float(v)

    result: List[Dict[str, Any]] = []

    for seg in state_boundaries:
        a0, a1, name, meta = seg
        a0 = int(max(0, min(int(a0), n_samples)))
        a1 = int(max(0, min(int(a1), n_samples)))
        if a1 <= a0:
            continue
        if name not in ("S1", "systole", "S2", "diastole"):
            continue

        seg_dur_sec = (a1 - a0) / SR
        width = a1 - a0
        t_mid = 0.5 * (a0 + a1) / SR
        bpm = _bpm_at_sample(int((a0 + a1) // 2))
        ivs = calculate_bpm_intervals(bpm, params)

        durations = phase_durations(
            t_mid, bpm, ivs, measured_systole_t, measured_systole_dur, measured_diastole_t, measured_diastole_dur,
        )
        cyc0 = sum(max(1, round(sec * SR)) for sec in durations)
        min_extra = int(round((1.0 - MAX_SCALE) * float(max(1, cyc0))))
        need_wide = max(4, min_extra)
        if width < need_wide:
            continue

        gap_region_lo = a0
        gap_region_hi = a1
        gap_region_lo_orig = int(gap_region_lo)

        try:
            _pk_sens = _detect_sensitive_peaks_in_large_gap_windows(
                audio_envelope, sample_rate,
                [{"start_sample": int(gap_region_lo), "end_sample": int(gap_region_hi)}],
                params,
                prominence_quantile=_q_sens,
                dynamic_noise_floor_series=dynamic_noise_floor_series,
            )
        except Exception:
            _pk_sens = np.asarray([], dtype=np.int64)

        if _pk_sens is None or len(_pk_sens) == 0:
            if quiet_windows_out is not None:
                try:
                    quiet_windows_out.append({
                        "start_sample": int(gap_region_lo_orig),
                        "end_sample": int(gap_region_hi),
                        "gap_region_candidate_state": str(name),
                        "trigger": "quiet_entire_gap_region",
                    })
                except Exception:
                    pass
            continue

        try:
            first_pk_i = int(np.min(np.asarray(_pk_sens, dtype=np.int64)))
        except Exception:
            continue

        s1_sec_nom = float(ivs.get("s1_nominal", 0.040))
        s1_expected = max(1, int(round(s1_sec_nom * SR)))
        pre_pad = max(0, int(s1_expected // 2))
        new_gap_region_lo = int(first_pk_i) - int(pre_pad)
        new_gap_region_lo = int(max(int(a0), min(int(new_gap_region_lo), int(gap_region_hi))))

        if new_gap_region_lo > gap_region_lo_orig and quiet_windows_out is not None:
            try:
                quiet_windows_out.append({
                    "start_sample": int(gap_region_lo_orig),
                    "end_sample": int(new_gap_region_lo),
                    "gap_region_candidate_state": str(name),
                    "trigger": "trim_quiet_prefix",
                    "first_sensitive_peak_sample": int(first_pk_i),
                    "s1_expected_samples": int(s1_expected),
                    "pre_pad_samples": int(pre_pad),
                })
            except Exception:
                pass

        gap_region_lo = int(new_gap_region_lo)

        _min_feasible_samples = int(round(float(ivs.get("min_feasible_cycle", 0.24)) * SR))
        if gap_region_hi - gap_region_lo < max(4, _min_feasible_samples):
            continue

        try:
            _pk_sens_arr = np.asarray(_pk_sens, dtype=np.int64)
            _in_region = _pk_sens_arr[
                (_pk_sens_arr >= int(gap_region_lo)) & (_pk_sens_arr < int(gap_region_hi))
            ]
            n_sens = int(_in_region.size)
            # Preserve the original peaks because rescanning a trimmed window can differ.
            sensitive_peaks_samples = [int(x) for x in _in_region.tolist()]
        except Exception:
            _in_region = np.asarray([], dtype=np.int64)
            n_sens = 0
            sensitive_peaks_samples = []

        # Noise-floor gate: if the in-region peaks don't tower over the local noise,
        # this is silent-pause ripple, not a faint beat train — do not make it a gap
        # Record it as a quiet window.
        if not _peaks_clear_noise_floor(_in_region):
            if quiet_windows_out is not None:
                try:
                    quiet_windows_out.append({
                        "start_sample": int(gap_region_lo),
                        "end_sample": int(gap_region_hi),
                        "gap_region_candidate_state": str(name),
                        "trigger": "noise_below_floor",
                        "n_sensitive_peaks": int(n_sens),
                    })
                except Exception:
                    pass
            continue

        s1_right: Optional[int] = None
        if isinstance(meta, dict) and meta.get("s1_next") is not None:
            s1_right = int(meta["s1_next"])

        gap_dur_sec = (gap_region_hi - gap_region_lo) / SR

        result.append({
            "start_sample": int(gap_region_lo),
            "end_sample": int(gap_region_hi),
            "source_seg_start": int(a0),
            "source_seg_end": int(a1),
            "segment_name": str(name),
            "segment_duration_sec": float(seg_dur_sec),
            "gap_region_duration_sec": float(gap_dur_sec),
            "bpm_at_mid": float(bpm),
            "cyc0_samples": int(cyc0),
            "n_sensitive_peaks": int(n_sens),
            "sensitive_peaks_samples": sensitive_peaks_samples,
            "first_sensitive_peak_sample": int(first_pk_i),
            "s1_right": s1_right,
        })

    return result


def gap_diagnostics(boundaries, envelope, sample_rate, bpm_prior, fallback_bpm, params, curves, noise_floor):
    """Collect optional plot overlays from the final timeline."""
    quiet = []
    windows = _pass3_find_gap_windows(
        boundaries, len(envelope), bpm_prior, fallback_bpm, sample_rate, params, envelope,
        measured_systole_t=curves["systole_times"],
        measured_systole_dur=curves["systole"],
        measured_diastole_t=curves["diastole_times"],
        measured_diastole_dur=curves["diastole"],
        dynamic_noise_floor_series=noise_floor,
        quiet_windows_out=quiet,
    )
    overlays = {
        "pass3_large_gap_windows_samples": windows,
        "pass3_gap_decision_peaks_sensitive": sorted({
            peak for window in windows for peak in window["sensitive_peaks_samples"]
        }),
    }
    if quiet:
        overlays["pass3_gap_quiet_windows_samples"] = quiet
    for mode in ("insensitive", "sensitive"):
        peaks = _detect_sensitive_peaks_in_large_gap_windows(
            envelope, sample_rate, windows, params,
            prominence_quantile=float(param(params, f"pass3_gap_recovery_peak_prominence_quantile_{mode}")),
            dynamic_noise_floor_series=noise_floor,
        ) if windows else np.empty(0, dtype=np.int64)
        overlays[f"pass3_large_gap_recovered_peaks_{mode}"] = peaks.tolist()
    return overlays
