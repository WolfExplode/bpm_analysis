"""
correction.py — Pass 3 cardiac-cycle correction and state-timeline generation.

Entry point: run_pass3_correction().
"""

import bisect
import logging
import math
from typing import Any, Dict, List, Optional, Tuple
from .analysis_data_schema import AnalysisData

import numpy as np
import pandas as pd
from .gap_diagnostics import gap_diagnostics
from .pass3_curves import dense_raster, phase_durations
from .confidence_engine import calculate_bpm_intervals
from .hrv import median_mad_keep_mask_time_window, filter_interval_durations_by_limits
from .config import param
from . import phase_decision


# ─────────────────────────────────────────────────────────────────────────────
# State encoding constants (shared with pipeline / plotting)
# ─────────────────────────────────────────────────────────────────────────────

STATE_S1 = 0
STATE_SYSTOLE = 1
STATE_S2 = 2
STATE_DIASTOLE = 3
# Samples inside HF-noise windows when pass3_enable_noise_repair clears untrusted labels.
STATE_UNKNOWN = 4

STATE_LABELS_ENCODING: Dict[str, int] = {
    "S1": STATE_S1,
    "systole": STATE_SYSTOLE,
    "S2": STATE_S2,
    "diastole": STATE_DIASTOLE,
    "unknown": STATE_UNKNOWN,
}

# ─────────────────────────────────────────────────────────────────────────────
# BPM interpolation and transient edge detection
# ─────────────────────────────────────────────────────────────────────────────

def _bpm_at_time(
    t_sec: float,
    lt_source: Any,
    fallback_bpm: float,
) -> float:
    """
    Interpolate BPM at time t_sec from a raster-backed source.

    Accepts:
    - (times, bpm) tuple/list of arrays
    - dict with {"times": ..., "bpm": ...}
    - pd.Series indexed by time (legacy; allowed for now)
    """
    if lt_source is None:
        return fallback_bpm
    try:
        times = None
        values = None
        if isinstance(lt_source, (tuple, list)) and len(lt_source) == 2:
            times, values = lt_source
        elif isinstance(lt_source, dict):
            times = lt_source.get("times")
            values = lt_source.get("bpm")
        elif isinstance(lt_source, pd.Series):
            if getattr(lt_source, "empty", True):
                return fallback_bpm
            times = lt_source.index.values
            values = lt_source.values
        else:
            return fallback_bpm

        times = np.asarray(times, dtype=np.float64)
        values = np.asarray(values, dtype=np.float64)
        if len(times) < 2 or len(times) != len(values):
            return fallback_bpm
        bpm = float(np.interp(float(t_sec), times, values, left=float(values[0]), right=float(values[-1])))
        if not np.isfinite(bpm) or bpm <= 0:
            return fallback_bpm
        return bpm
    except Exception:
        return fallback_bpm


def _find_transient_bounds(
    peak_idx: int,
    half_window: int,
    min_half: int,
    max_half: int,
    n_samples: int,
    audio_envelope: np.ndarray,
    edge_alpha: float,
    edge_n_exp: float,
) -> Tuple[int, int]:
    """
    Return (start, end) as a [start, end) sample slice for the transient at peak_idx.

    Walks outward through a super-Gaussian-weighted envelope until the weighted value
    drops to edge_alpha * peak_weighted_value.  half_window is a hard cap; min/max_half
    clamp the result to physiology bounds.  Falls back to fixed half_window on error.
    """
    try:
        left = max(0, peak_idx - half_window)
        right = min(n_samples - 1, peak_idx + half_window)
        n_win = right - left + 1
        sigma = max(1.0, n_win / 4.0)
        dist = np.abs(np.arange(left, right + 1, dtype=np.float64) - peak_idx)
        weights = np.exp(-((dist / sigma) ** edge_n_exp))
        weighted_env = weights * audio_envelope[left: right + 1]
        center_offset = peak_idx - left
        peak_val = float(weighted_env[center_offset])
        if peak_val <= 0.0:
            raise ValueError("zero peak")
        thresh = edge_alpha * peak_val

        start = left
        for k in range(center_offset - 1, -1, -1):
            if weighted_env[k] <= thresh:
                start = left + k + 1
                break

        end = right
        for k in range(center_offset + 1, len(weighted_env)):
            if weighted_env[k] <= thresh:
                end = left + k - 1
                break

        start = max(start, peak_idx - max_half)
        end = min(end, peak_idx + max_half)
        start = min(start, peak_idx - min_half)
        end = max(end, peak_idx + min_half)
        start = max(0, start)
        end = min(n_samples - 1, end)
        return int(start), int(end + 1)
    except Exception:
        return max(0, peak_idx - half_window), min(n_samples, peak_idx + half_window + 1)


# ─────────────────────────────────────────────────────────────────────────────
# Hover / correction note formatters (used by _build_reasoning_payload)
# ─────────────────────────────────────────────────────────────────────────────

def _fmt_corr_note(c: Dict[str, Any], sample_rate: float) -> str:
    """Return a warning line describing the direct correction applied."""
    ctype = c.get("type", "")
    if ctype == "resnap_s2":
        new_sys = round((c.get("new_s2", 0) - c.get("s1", 0)) / sample_rate * 1000)
        return f"\u26a0 Systole out of range \u2014 S2 repositioned, systole now {new_sys}ms"
    if ctype == "insert_s1":
        return f"\u26a0 RR gap too long \u2014 missing beat inserted at {c.get('t_expected_sec', 0):.2f}s"
    if ctype == "remove_false_s1":
        return (
            f"\u26a0 Both systole+diastole too short \u2014 false beat at "
            f"{c.get('removed_s1', 0) / sample_rate:.2f}s removed"
        )
    if ctype == "flip_demote_s1":
        old_t = c.get("old_s1_next", 0) / sample_rate
        new_t = c.get("new_s1_next", 0) / sample_rate
        return (
            f"\u26a0 Diastole too short \u2014 beat at {old_t:.2f}s re-labeled as S2, "
            f"new S1 at {new_t:.2f}s"
        )
    if ctype in ("sensitive_peak", "spectral_s2"):
        new_sys = round(c.get("new_systole_sec", 0) * 1000)
        method = "sensitive peak detection" if ctype == "sensitive_peak" else "spectral fingerprint"
        return f"\u26a0 Systole too long \u2014 faint S2 found via {method}, systole now {new_sys}ms"
    return f"\u26a0 Correction applied ({ctype})"


def _fmt_cascade_note(src: Dict[str, Any], sample_rate: float) -> str:
    """Return an info line describing an upstream correction that shifted this segment."""
    ctype = src.get("type", "")
    src_t = src.get("s1", src.get("s1_prev", 0)) / sample_rate
    label = {
        "resnap_s2": "S2 resnap",
        "insert_s1": "beat insertion",
        "remove_false_s1": "false beat removal",
        "flip_demote_s1": "S1/S2 flip correction",
        "sensitive_peak": "faint-S2 detection",
        "spectral_s2": "spectral S2 detection",
    }.get(ctype, ctype)
    return f"\u2139 Shifted by {label} at {src_t:.2f}s; duration still within expected range"


# ─────────────────────────────────────────────────────────────────────────────
# Boundary geometry — paint state spans from S1/S2 peaks, resolve overlaps
# ─────────────────────────────────────────────────────────────────────────────

def _resolve_boundary_overlap(
    s1_start: int, s1_end: int,
    s2_start: int, s2_end: int,
    s1_next: int,
) -> Tuple[int, int, int, int]:
    """Resolve S1/S2 window overlaps and clip S2 end to the next cycle boundary."""
    if s2_start < s1_end:
        mid = (s1_end + s2_start) // 2
        s1_end = max(s1_start + 1, min(s1_end, mid))
        s2_start = max(s2_start, s1_end)
    if s2_end >= s1_next:
        s2_end = min(s2_end, s1_next)
    return s1_start, s1_end, s2_start, s2_end


def _paint_state_boundaries(
    s1: int,
    s2: int,
    s1_next: int,
    s1_half: int,
    s2_half: int,
    n_samples: int,
    audio_envelope: Optional[np.ndarray] = None,
    edge_alpha: float = 0.03,
    edge_n_exp: float = 4.0,
    min_s1_half: int = 1,
    max_s1_half: int = 50,
    min_s2_half: int = 1,
    max_s2_half: int = 50,
    use_transient_detection: bool = False,
) -> Tuple[int, int, int, int]:
    """
    Compute (s1_start, s1_end, s2_start, s2_end) for one cardiac cycle.

    use_transient_detection=True (final timeline): envelope-based edge detection via
    _find_transient_bounds; requires audio_envelope.
    use_transient_detection=False (before-correction snapshot): fixed ±half-window.
    """
    if use_transient_detection and audio_envelope is not None:
        s1_start, s1_end = _find_transient_bounds(
            s1, s1_half, min_s1_half, max_s1_half, n_samples, audio_envelope, edge_alpha, edge_n_exp,
        )
        s2_start, s2_end = _find_transient_bounds(
            s2, s2_half, min_s2_half, max_s2_half, n_samples, audio_envelope, edge_alpha, edge_n_exp,
        )
    else:
        s1_start = max(0, s1 - s1_half)
        s1_end = min(n_samples, s1 + s1_half + 1)
        s2_start = max(0, s2 - s2_half)
        s2_end = min(n_samples, s2 + s2_half + 1)

    s1_start, s1_end, s2_start, s2_end = _resolve_boundary_overlap(
        s1_start, s1_end, s2_start, s2_end, s1_next,
    )
    return s1_start, s1_end, s2_start, s2_end


def _hover_audio_time_mmssmmm(sample_idx: int, sample_rate: float) -> str:
    """Wall-clock style time from start of audio: M:SS.mmm (minutes may exceed two digits)."""
    sr = float(max(sample_rate, 1e-9))
    t = float(sample_idx) / sr
    m = int(t // 60)
    s = t - 60.0 * m
    return f"{m}:{s:06.3f}"


def _envelope_align_duration_note(phase: str, before_ms: int, after_ms: int) -> str:
    """Hover line: fixed ±window duration vs envelope-aligned duration (Pass 3 final paint)."""
    label = {"S1": "S1", "S2": "S2", "systole": "Systole", "diastole": "Diastole"}.get(phase, phase)
    if before_ms == after_ms:
        return (
            f"\u2139 {label}: duration unchanged at {after_ms}ms "
            f"(envelope bounds matched the fixed \u00b1window span)."
        )
    return (
        f"\u2139 {label}: duration altered to align with envelope bounds "
        f"(from {before_ms}ms to {after_ms}ms)."
    )


def _s2_index_hover_note(
    s1: int,
    s2: int,
    s1_next: int,
    s1_s2_pairs: Optional[List[Tuple[int, int]]],
    ivs: Dict,
    sample_rate: float,
) -> str:
    """Short S2 peak-time line for hover (Pass 2 pair vs BPM nominal)."""
    pair_map = {int(a): int(b) for a, b in (s1_s2_pairs or [])}
    s2_p2 = pair_map.get(int(s1))
    in_w = s2_p2 is not None and s1 < int(s2_p2) < s1_next
    s1_s2_nom = float(ivs.get("s1_s2_nominal", 0.30))
    sr = float(sample_rate)
    s2i = int(s2)
    t_here = _hover_audio_time_mmssmmm(s2i, sr)

    if in_w and s2i == int(s2_p2):
        return f"\u2139 S2: location unchanged at {t_here}."

    if in_w:
        t_from = _hover_audio_time_mmssmmm(int(s2_p2), sr)
        t_to = _hover_audio_time_mmssmmm(s2i, sr)
        return f"\u2139 S2: location altered from {t_from} to {t_to}."

    return (
        f"\u2139 S2: at {t_here} from BPM nominal s1_s2 ({s1_s2_nom:.3f}s); no Pass 2 pair in this RR window."
    )


# \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
# Reasoning payload builder (assembles per-cycle debug hover data)
# \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500

def _build_reasoning_payload(
    s1: int,
    s1_start: int,
    s1_end: int,
    s2: int,
    s2_start: int,
    s2_end: int,
    s1_next: int,
    ivs: Dict,
    direct_corrections: List[Dict],
    cascade_src: Optional[Dict],
    before_s2: Optional[int],
    before_s1nxt: Optional[int],
    sample_rate: float,
    shift_thresh_samp: int,
    *,
    hover_debug_geometry: bool = False,
    hover_s1_s2_pairs: Optional[List[Tuple[int, int]]] = None,
    hover_s1_half: int = 0,
    hover_s2_half: int = 0,
    hover_n_samples: int = 0,
) -> Dict[str, Any]:
    """Build expected/measured ms + warning notes per state for the HTML overlay (cardiac strip hover)."""
    _exp_s1_ms  = round(ivs.get("s1_nominal",    0.040) * 1000)
    _exp_sys_ms = round(ivs.get("s1_s2_nominal", 0.300) * 1000)
    _exp_s2_ms  = round(ivs.get("s2_nominal",    0.030) * 1000)
    _exp_dia_ms = round(ivs.get("s2_s1_nominal", 0.400) * 1000)

    _meas_s1_ms  = round((s1_end   - s1_start) / sample_rate * 1000) if s1_end   > s1_start else 0
    _meas_sys_ms = round((s2_start - s1_end)   / sample_rate * 1000) if s2_start > s1_end   else 0
    _meas_s2_ms  = round((s2_end   - s2_start) / sample_rate * 1000) if s2_end   > s2_start else 0
    _meas_dia_ms = round((s1_next  - s2_end)   / sample_rate * 1000) if s1_next  > s2_end   else 0

    _s1_notes  = [_fmt_corr_note(c, sample_rate) for c in direct_corrections
                  if c.get("type") == "remove_false_s1"]
    _sys_notes = [_fmt_corr_note(c, sample_rate) for c in direct_corrections
                  if c.get("type") in ("resnap_s2", "flip_demote_s1", "sensitive_peak", "spectral_s2")]
    _s2_notes  = [_fmt_corr_note(c, sample_rate) for c in direct_corrections
                  if c.get("type") in ("resnap_s2", "flip_demote_s1", "sensitive_peak", "spectral_s2")]
    _dia_notes = [_fmt_corr_note(c, sample_rate) for c in direct_corrections
                  if c.get("type") in ("insert_s1", "flip_demote_s1")]

    if cascade_src:
        if not _sys_notes and before_s2 is not None and abs(before_s2 - s2) > shift_thresh_samp:
            _sys_notes.append(_fmt_cascade_note(cascade_src, sample_rate))
        if not _dia_notes and before_s1nxt is not None and abs(before_s1nxt - s1_next) > shift_thresh_samp:
            _dia_notes.append(_fmt_cascade_note(cascade_src, sample_rate))
        if not _s2_notes and before_s2 is not None and abs(before_s2 - s2) > shift_thresh_samp:
            _s2_notes.append(_fmt_cascade_note(cascade_src, sample_rate))

    if hover_debug_geometry:
        if hover_n_samples > 0 and hover_s1_half >= 1 and hover_s2_half >= 1:
            fs1s, fs1e, fs2s, fs2e = _paint_state_boundaries(
                s1, s2, s1_next, hover_s1_half, hover_s2_half, hover_n_samples,
                use_transient_detection=False,
            )
            bf_s1 = round((fs1e - fs1s) / sample_rate * 1000) if fs1e > fs1s else 0
            bf_s2 = round((fs2e - fs2s) / sample_rate * 1000) if fs2e > fs2s else 0
            bf_sys = round((fs2s - fs1e) / sample_rate * 1000) if fs2s > fs1e else 0
            bf_dia = round((s1_next - fs2e) / sample_rate * 1000) if s1_next > fs2e else 0
            _s1_notes = [_envelope_align_duration_note("S1", bf_s1, _meas_s1_ms)] + _s1_notes
            _sys_notes = [_envelope_align_duration_note("systole", bf_sys, _meas_sys_ms)] + _sys_notes
            _s2_notes = (
                [_envelope_align_duration_note("S2", bf_s2, _meas_s2_ms)]
                + [_s2_index_hover_note(s1, s2, s1_next, hover_s1_s2_pairs, ivs, sample_rate)]
                + _s2_notes
            )
            _dia_notes = [_envelope_align_duration_note("diastole", bf_dia, _meas_dia_ms)] + _dia_notes
        else:
            _s1_notes = [
                f"\u2139 S1: duration {_meas_s1_ms}ms (envelope-aligned; fixed-window baseline unavailable).",
            ] + _s1_notes
            _sys_notes = [
                f"\u2139 Systole: duration {_meas_sys_ms}ms (gap after envelope paint).",
            ] + _sys_notes
            _s2_notes = (
                [f"\u2139 S2: duration {_meas_s2_ms}ms (envelope-aligned; fixed-window baseline unavailable)."]
                + [_s2_index_hover_note(s1, s2, s1_next, hover_s1_s2_pairs, ivs, sample_rate)]
                + _s2_notes
            )
            _dia_notes = [
                f"\u2139 Diastole: duration {_meas_dia_ms}ms (gap after envelope paint).",
            ] + _dia_notes

    return {
        "S1":       {"expected_ms": _exp_s1_ms,  "measured_ms": _meas_s1_ms,  "notes": _s1_notes},
        "systole":  {"expected_ms": _exp_sys_ms, "measured_ms": _meas_sys_ms, "notes": _sys_notes},
        "S2":       {"expected_ms": _exp_s2_ms,  "measured_ms": _meas_s2_ms,  "notes": _s2_notes},
        "diastole": {"expected_ms": _exp_dia_ms, "measured_ms": _meas_dia_ms, "notes": _dia_notes},
    }


# ─────────────────────────────────────────────────────────────────────────────
# S2 events rebuild — synthesize S2 positions from S1 list + BPM prior
# ─────────────────────────────────────────────────────────────────────────────

def _rebuild_s2_events(
    s1_list: List[int],
    lt_series: Optional[pd.Series],
    fallback_bpm: float,
    sample_rate: int,
    params: Dict,
    seed_s2_events: Optional[List[int]] = None,
) -> List[int]:
    """One S2 index per RR interval: Pass 2 seed when valid, else BPM nominal clamp."""
    seed = seed_s2_events
    s2_events: List[int] = []
    for j in range(len(s1_list) - 1):
        a = int(s1_list[j])
        b = int(s1_list[j + 1])
        if b <= a:
            s2_events.append(int(a))
            continue
        if seed is not None and j < len(seed):
            sj = int(seed[j])
            if a < sj < b:
                s2_events.append(int(max(a + 1, min(sj, b - 1))))
                continue
        t_a = a / float(sample_rate)
        bpm_a = _bpm_at_time(t_a, lt_series, fallback_bpm)
        ivs_a = calculate_bpm_intervals(bpm_a, params)
        s1_s2_nominal_a = float(ivs_a.get("s1_s2_nominal", 0.30))
        s2_pred_a = int(round(a + s1_s2_nominal_a * sample_rate))
        s2_events.append(int(max(a + 1, min(s2_pred_a, b - 1))))
    return s2_events


# ─────────────────────────────────────────────────────────────────────────────
# Noise interval utilities — convert segments to sample ranges, merge, query
# ─────────────────────────────────────────────────────────────────────────────

def _noise_sample_intervals(
    noise_event_segments: Optional[List[Dict[str, Any]]],
    sample_rate: int,
    n_samples: int,
) -> List[Tuple[int, int]]:
    """Convert noise_event_segments (seconds) to half-open sample intervals [lo, hi)."""
    out: List[Tuple[int, int]] = []
    if not noise_event_segments or sample_rate <= 0 or n_samples <= 0:
        return out
    for seg in noise_event_segments:
        if not isinstance(seg, dict):
            continue
        try:
            t0 = float(seg.get("start", float("nan")))
            t1 = float(seg.get("end", float("nan")))
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(t0) and math.isfinite(t1)) or t1 <= t0:
            continue
        lo = int(math.floor(t0 * sample_rate))
        hi = int(math.ceil(t1 * sample_rate))
        lo = max(0, lo)
        hi = min(n_samples, max(lo + 1, hi))
        out.append((lo, hi))
    return out


def _merge_sorted_intervals(ivs: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    if not ivs:
        return []
    s = sorted(ivs, key=lambda t: (t[0], t[1]))
    out: List[Tuple[int, int]] = [s[0]]
    for a, b in s[1:]:
        la, lb = out[-1]
        if a <= lb:
            out[-1] = (la, max(lb, b))
        else:
            out.append((a, b))
    return out


def _half_open_intervals_intersect(a0: int, a1: int, b0: int, b1: int) -> bool:
    """True iff [a0, a1) and [b0, b1) overlap (half-open)."""
    return int(b0) < int(a1) and int(b1) > int(a0)


def _span_intersects_merged_noise(
    lo: int, hi: int, merged: List[Tuple[int, int]], n_samples: int,
) -> bool:
    """True if [lo, hi) overlaps any merged HF-noise interval."""
    for nlo, nhi in merged:
        nlo = max(0, int(nlo))
        nhi = min(n_samples, int(nhi))
        if nhi <= nlo:
            continue
        if _half_open_intervals_intersect(lo, hi, nlo, nhi):
            return True
    return False


# ─────────────────────────────────────────────────────────────────────────────
# BPM raster construction — build smooth BPM series from clean RR intervals
# ─────────────────────────────────────────────────────────────────────────────

def _build_lt_bpm_series_from_clean_rr(
    s1_peaks: np.ndarray,
    noise_ivs: List[Tuple[int, int]],
    sample_rate: int,
    n_samples: int,
    params: Optional[Dict] = None,
) -> Optional[pd.Series]:
    """
    Build a time-indexed BPM series from S1→S1 intervals that do NOT intersect HF-noise.

    Each retained interval contributes one (t_mid, bpm) point:
      t_mid = midpoint time of the RR interval, bpm = 60 / RR_sec.

    Applies the same light cleaning used for measured systole/diastole curves:
      - local MAD outlier removal in a rolling time window
      - small Gaussian-weighted rolling mean smoothing

    Returns None if there are not enough clean intervals to interpolate (need >=2).
    """
    if sample_rate <= 0:
        return None
    peaks = np.asarray(s1_peaks, dtype=np.int64)
    if len(peaks) < 2:
        return None
    merged = _merge_sorted_intervals(noise_ivs or [])
    if merged and int(merged[0][0]) == 0:
        # Mirror _pass3_clear_states_in_hf_noise: ignore the first noise span at file start.
        merged = merged[1:]

    t_list: List[float] = []
    bpm_list: List[float] = []
    sr = float(sample_rate)
    for i in range(len(peaks) - 1):
        a = int(peaks[i])
        b = int(peaks[i + 1])
        if b <= a:
            continue
        if merged and _span_intersects_merged_noise(a, b, merged, n_samples):
            continue
        rr_sec = (b - a) / sr
        if not np.isfinite(rr_sec) or rr_sec <= 0:
            continue
        bpm = 60.0 / rr_sec
        if not np.isfinite(bpm) or bpm <= 0:
            continue
        t_mid = 0.5 * (a + b) / sr
        t_list.append(float(t_mid))
        bpm_list.append(float(bpm))

    if len(t_list) < 2:
        return None
    t = np.asarray(t_list, dtype=np.float64)
    y = np.asarray(bpm_list, dtype=np.float64)
    order = np.argsort(t)
    t = t[order]
    y = y[order]

    # Reuse the measured-phase cleaner (MAD + light Gaussian smoothing).
    # We pass noise_ivs=None because RR intervals were already excluded by intersection tests.
    t2, y2 = _pass3_clean_duration_series(t, y, noise_ivs=None, sample_rate=sample_rate, params=(params or {}))
    if len(t2) < 2:
        return None
    return pd.Series(y2, index=t2, dtype=float)


# ─────────────────────────────────────────────────────────────────────────────
# Noise repair — clear state labels inside HF-noise windows and rebuild
# ─────────────────────────────────────────────────────────────────────────────

def _frequent_s1_noise_overlap(boundaries, intervals, n_samples):
    """Avoid interpolating over repeated acoustic beats that trip the HF gate."""
    sounds = [(a, b) for a, b, state, _ in boundaries if state == "S1"]
    if len(sounds) < 8:
        return False
    merged = _merge_sorted_intervals(intervals)
    if merged and merged[0][0] == 0:
        merged = merged[1:]  # Same exemption as the repair pass.
    flagged = sum(_span_intersects_merged_noise(a, b, merged, n_samples) for a, b in sounds)
    return flagged >= 0.25 * len(sounds)


def _pass3_clear_states_in_hf_noise(
    state_labels: np.ndarray,
    state_boundaries: List[Tuple],
    noise_ivs: List[Tuple[int, int]],
    n_samples: int,
) -> Tuple[np.ndarray, List[Tuple]]:
    """
    HF noise repair (merged preprocessing windows), per beat on the timeline. A beat is
    an S1 segment plus the segments after it up to the next S1; the last beat (no next
    S1) is never cleared.

    - If the beat's **S1** intersects noise, drop the whole beat and clear its dense
      labels ``[S1 start, next S1 start)``.

    - If only its **diastole** intersects noise, keep the S1, drop the rest of the beat
      and clear ``[S1 end, next S1 start)``.

    Exactly the dropped samples are cleared, so the rebuild never paints over a
    segment that was kept (the overlap bug). Beats are read from the timeline, not
    from the ``s1`` meta keys, which the phase decision does not keep consistent.

    The **first merged** HF-noise interval **starting at sample 0** is ignored for this
    repair only: clearing there would remove early S1 runs and Pass 3 state-timeline BPM would
    have no points for the start of the file. Later noise windows still trigger clearing.
    """
    merged = _merge_sorted_intervals(noise_ivs)
    if merged and int(merged[0][0]) == 0:
        merged = merged[1:]
    if not merged:
        return state_labels, state_boundaries

    segs = sorted(state_boundaries, key=lambda s: (int(s[0]), int(s[1])))
    s1_idx = [i for i, s in enumerate(segs) if s[2] == "S1"]
    drop: set = set()
    for k in range(len(s1_idx) - 1):
        i, j = s1_idx[k], s1_idx[k + 1]
        s1_lo, s1_hi = int(segs[i][0]), int(segs[i][1])
        next_s1_lo = int(segs[j][0])
        if _span_intersects_merged_noise(s1_lo, s1_hi, merged, n_samples):
            lo, first = s1_lo, i
        elif any(segs[m][2] == "diastole"
                 and _span_intersects_merged_noise(int(segs[m][0]), int(segs[m][1]), merged, n_samples)
                 for m in range(i + 1, j)):
            lo, first = s1_hi, i + 1
        else:
            continue
        drop.update(range(first, j))
        hi = min(n_samples, next_s1_lo)
        if hi > lo:
            state_labels[max(0, lo):hi] = STATE_UNKNOWN
    if not drop:
        return state_labels, state_boundaries
    return state_labels, [s for i, s in enumerate(segs) if i not in drop]


# ─────────────────────────────────────────────────────────────────────────────
# Correction reasoning record builders (for debug overlay in HTML plots)
# ─────────────────────────────────────────────────────────────────────────────

def _pass3_rebuild_reasoning(
    phase: str,
    ivs: Dict,
    sample_rate: int,
    lo: int,
    hi: int,
) -> Dict[str, Any]:
    """Per-phase hover payload for segments filled by state rebuild (matches cardiac strip tooltip)."""
    sr = float(sample_rate)
    meas_ms = int(round((hi - lo) / sr * 1000.0)) if hi > lo else 0
    if phase == "S1":
        exp_ms = int(round(float(ivs.get("s1_nominal", 0.040)) * 1000.0))
    elif phase == "systole":
        exp_ms = int(round(float(ivs.get("s1_s2_nominal", 0.300)) * 1000.0))
    elif phase == "S2":
        exp_ms = int(round(float(ivs.get("s2_nominal", 0.030)) * 1000.0))
    else:
        exp_ms = int(round(float(ivs.get("s2_s1_nominal", 0.400)) * 1000.0))
    return {
        "expected_ms": exp_ms,
        "measured_ms": meas_ms,
        "notes": ["Regenerated in noisy region (noise repair)."],
    }


# ─────────────────────────────────────────────────────────────────────────────
# Duration series cleaning and phase-curve measurement
# ─────────────────────────────────────────────────────────────────────────────

def _pass3_clean_duration_series(
    t_raw: np.ndarray,
    d_raw: np.ndarray,
    noise_ivs: Optional[List[Tuple[int, int]]],
    sample_rate: int,
    params: Optional[Dict] = None,
    *,
    duration_kind: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Shared post-processing for measured systole / diastole series:
      0. Optional: drop durations outside wide systole/diastole clamps (when duration_kind is set).
      1. Drop points whose time falls inside a noise interval.
      2. Local median ± k*MAD in a rolling time window (same helper as systole interval curve).
      3. Gaussian-weighted rolling mean (sigma=1 beat, half-window=3 beats) — light smoothing
         that keeps values close to measured data while removing beat-to-beat jitter.

    When duration_kind is None, step 0 is skipped (used e.g. for BPM series cleaning).
    Input arrays must already be sorted by time.
    """
    if len(t_raw) == 0:
        return t_raw.copy(), d_raw.copy()

    t = t_raw.copy()
    d = d_raw.copy()
    pc = params or {}

    if duration_kind in ("systole", "diastole"):
        t, d = filter_interval_durations_by_limits(
            t, d, kind=str(duration_kind), params=pc,
        )
        if len(t) == 0:
            return t, d

    # 1. Remove points inside noise intervals.
    if noise_ivs:
        sr = float(sample_rate)
        keep = np.ones(len(t), dtype=bool)
        for lo_samp, hi_samp in noise_ivs:
            lo_sec = lo_samp / sr
            hi_sec = hi_samp / sr
            keep &= ~((t >= lo_sec) & (t < hi_sec))
        t = t[keep]
        d = d[keep]

    if len(t) == 0:
        return t, d

    # 2. Local MAD outlier removal (time window around each point).
    half_win = float(pc.get(
        "pass3_measured_phase_outlier_window_sec",
        pc.get("systole_outlier_window_sec", param(pc, "s1_s2_outlier_window_sec")),
    ))
    mad_k = float(pc.get(
        "pass3_measured_phase_outlier_mad_k",
        pc.get("systole_outlier_mad_k", param(pc, "s1_s2_outlier_mad_k")),
    ))
    if len(t) >= 2:
        keep = median_mad_keep_mask_time_window(t, d, half_win, mad_k)
        t = t[keep]
        d = d[keep]

    if len(t) == 0:
        return t, d

    # 3. Gaussian-weighted rolling mean (light smoothing — keeps data close to measured values).
    #    Kernel sigma = 1 beat (window = 5 beats each side at ≥ 3σ), edge samples handled via
    #    explicit per-point weighted sum so boundaries don't pull toward zero.
    if len(d) >= 3:
        sigma = 1.0  # beats; small → stays close to data
        half_kern = max(1, int(math.ceil(3.0 * sigma)))
        kernel_idx = np.arange(-half_kern, half_kern + 1, dtype=np.float64)
        kernel = np.exp(-0.5 * (kernel_idx / sigma) ** 2)
        d_smooth = np.empty_like(d)
        for i in range(len(d)):
            lo = max(0, i - half_kern)
            hi = min(len(d), i + half_kern + 1)
            k_lo = lo - (i - half_kern)
            k_hi = k_lo + (hi - lo)
            w = kernel[k_lo:k_hi]
            d_smooth[i] = float(np.dot(d[lo:hi], w) / w.sum())
        d = d_smooth

    return t, d


def _measured_phase_series(
    phase: str,
    state_boundaries: List[Tuple],
    sample_rate: int,
    noise_ivs: Optional[List[Tuple[int, int]]] = None,
    params: Optional[Dict] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build (times_sec, durations_sec) for the measured phase from the current state boundaries.
    Noisy points are dropped, outliers removed, and the series is rolling-median smoothed.
    """
    sr = float(sample_rate)
    t_list: List[float] = []
    d_list: List[float] = []
    for s0, s1, st, _meta in (state_boundaries or []):
        if st != phase:
            continue
        a0 = float(s0)
        a1 = float(s1)
        if not np.isfinite(a0) or not np.isfinite(a1) or a1 <= a0:
            continue
        t_mid = (a0 + a1) / 2.0 / sr
        dur   = (a1 - a0) / sr
        if not np.isfinite(t_mid) or not np.isfinite(dur) or dur <= 0:
            continue
        t_list.append(float(t_mid))
        d_list.append(float(dur))
    if not t_list:
        return np.asarray([], dtype=np.float64), np.asarray([], dtype=np.float64)
    t = np.asarray(t_list, dtype=np.float64)
    d = np.asarray(d_list, dtype=np.float64)
    order = np.argsort(t)
    return _pass3_clean_duration_series(
        t[order], d[order], noise_ivs, sample_rate, params=params, duration_kind=phase,
    )



def _phase_curves(boundaries, sample_rate, n_samples, noise_ivs, params):
    """Measure both phases once per timeline and retain sparse points for the plots."""
    curves = {}
    for phase in ("systole", "diastole"):
        times, durations = _measured_phase_series(phase, boundaries, sample_rate, noise_ivs, params)
        curves[phase + "_t"] = times
        curves[phase + "_dur"] = durations
        curves[phase + "_times"], curves[phase] = dense_raster(times, durations, n_samples, sample_rate)
    return curves


def _clamp_sequential(segs: List[Tuple]) -> List[Tuple]:
    """Sort by start; end each segment no later than the next starts (later wins; of
    two starting together the shorter, inner one wins). Empty segments are dropped."""
    ordered = sorted(segs, key=lambda s: (int(s[0]), -int(s[1])))
    out: List[Tuple] = []
    for i, seg in enumerate(ordered):
        a0, a1 = int(seg[0]), int(seg[1])
        if i + 1 < len(ordered):
            a1 = min(a1, int(ordered[i + 1][0]))
        if a1 > a0:
            out.append((a0, a1) + tuple(seg[2:]))
    return out


def _pass3_make_sequential(state_boundaries: List[Tuple]) -> List[Tuple]:
    """Make the boundary list a partition of time: no two segments claim a sample.

    Painting extends sounds around their peaks and runs diastole / S2 up to the next
    S1 *peak*, so segments poke into the next one (whose start lies before that peak).
    Sounds (S1/S2) are resolved first, the later one winning the shared samples —
    matching the dense labels, which paint it last. Systole / diastole are the gaps
    between sounds: each keeps only the free space after the sound it starts in (or
    follows) and before the next sound, so one lying inside a sound vanishes (an S2
    that ran into the next S1 leaves no diastole).
    """
    sounds = _clamp_sequential([s for s in state_boundaries if s[2] in ("S1", "S2")])
    starts = [int(s[0]) for s in sounds]
    gaps: List[Tuple] = []
    for seg in state_boundaries:
        if seg[2] in ("S1", "S2"):
            continue
        a0, a1 = int(seg[0]), int(seg[1])
        k = bisect.bisect_right(starts, a0)  # sounds[k-1] is the last one starting <= a0
        if k > 0:
            a0 = max(a0, int(sounds[k - 1][1]))  # starts inside a sound: begin after it
        if k < len(sounds):
            a1 = min(a1, starts[k])
        if a1 > a0:
            gaps.append((a0, a1) + tuple(seg[2:]))
    return _clamp_sequential(sounds + gaps)


def _pass3_decide_phase(
    state_labels: np.ndarray,
    state_boundaries: List[Tuple],
    sample_rate: int,
    params: Dict,
) -> Tuple[np.ndarray, List[Tuple], int]:
    """Evidence-anchored S1/S2 phase decision.

    Decides each detected sound's S1/S2 label on the *stable* Beat centres, via
    the lens-combiner decoder in ``phase_decision``, then rebuilds the dense
    timeline from the chosen alternating chain. Called once, early (right after
    the initial build), so it observes fixed data — not geometry that later
    stages have mutated. Replaces the two post-hoc swap stages.

    Returns (state_labels, state_boundaries, n_changed).
    """
    if not bool(param(params, "pass3_interval_phase_relabel")):
        return state_labels, state_boundaries, 0
    ceiling = float(param(params, "pass3_global_phase_bpm_ceiling"))
    skip_pen = float(param(params, "pass3_phase_skip_penalty"))

    sounds = sorted(
        ((0.5 * (s + e), s, e, st, m) for s, e, st, m in state_boundaries
         if st in ("S1", "S2")),
        key=lambda x: x[0],
    )
    n = len(sounds)
    if n < 4:
        return state_labels, state_boundaries, 0
    centers = [c for c, *_ in sounds]
    incumbent = [st for _c, _s, _e, st, _m in sounds]  # Pass 2's S1/S2 per sound
    stick = float(param(params, "pass3_phase_stick_margin"))

    chain = phase_decision.decide_phase(
        centers, float(sample_rate), ceiling, skip_pen,
        incumbent=incumbent, stick_margin=stick,
    )
    if not chain:
        return state_labels, state_boundaries, 0

    gaps = [centers[i + 1] - centers[i] for i in range(n - 1)]
    med_gap = float(np.median(gaps)) if gaps else 0.0

    new_state = {i: lbl for i, lbl in chain}
    n_changed = sum(
        1 for i in range(n)
        if (i not in new_state and sounds[i][3] in ("S1", "S2"))
        or (i in new_state and new_state[i] != sounds[i][3])
    )
    if n_changed == 0:
        return state_labels, state_boundaries, 0

    def own_peak(i: int) -> int:
        """The sound's own peak: painted S1s carry it as meta "s1", S2s as "s2"."""
        c, _s, _e, old, m = sounds[i]
        pk = m.get("s1" if old == "S1" else "s2") if isinstance(m, dict) else None
        return int(pk) if pk is not None else int(round(c))

    # Re-key every segment to its decided cycle (the initial build's meta layout), so
    # later stages and the final S1 peak list follow the decision: an S2 relabelled S1
    # would otherwise still name the previous S1 as its "s1" and vanish from the peaks.
    nb: List[Tuple] = []
    chain_idx = [i for i, _ in chain]
    cyc_s1: Optional[int] = None
    cyc_s2: Optional[int] = None
    for k, i in enumerate(chain_idx):
        _c, s, e, old, m = sounds[i]
        lbl = new_state[i]
        pk = own_peak(i)
        meta = {key: v for key, v in (m if isinstance(m, dict) else {}).items()
                if key not in ("s1", "s2", "s1_next")}
        if lbl == "S1":
            cyc_s1, cyc_s2 = pk, None
            meta["s1"] = pk
        else:
            cyc_s2 = pk
            if cyc_s1 is not None:
                meta["s1"] = cyc_s1
            meta["s2"] = pk
        if lbl != old and isinstance(meta.get("reasoning"), dict):
            r = dict(meta["reasoning"])
            r["notes"] = list(r.get("notes") or []) + [f"Phase decision relabelled {old} → {lbl}."]
            meta["reasoning"] = r
        nb.append((s, e, lbl, meta))
        if k < len(chain_idx) - 1:
            j = chain_idx[k + 1]
            gap_s, gap_e = e, sounds[j][1]
            if gap_e <= gap_s:
                continue
            a, b = lbl, new_state[j]
            if a == "S1" and b == "S2":
                btw = "systole"
            elif a == "S2" and b == "S1":
                btw = "diastole"
            else:
                btw = "systole" if (gap_e - gap_s) < med_gap else "diastole"
            gap_meta = {"s1": cyc_s1, "s2": own_peak(j) if b == "S2" else cyc_s2}
            if b == "S1":
                gap_meta["s1_next"] = own_peak(j)
            nb.append((gap_s, gap_e, btw, {key: v for key, v in gap_meta.items() if v is not None}))

    new_labels = np.full(len(state_labels), STATE_DIASTOLE, dtype=state_labels.dtype)
    name_to_code = {"S1": STATE_S1, "systole": STATE_SYSTOLE,
                    "S2": STATE_S2, "diastole": STATE_DIASTOLE}
    for s, e, st, _m in nb:
        code = name_to_code.get(st)
        if code is None:
            continue
        a = max(0, int(s))
        b = min(len(new_labels), int(e))
        if b > a:
            new_labels[a:b] = code

    logging.info("Pass 3: phase decision changed %d/%d sounds (kept %d).",
                 n_changed, n, len(chain))
    return new_labels, nb, n_changed


def _pass3_rebuild_unknown_runs(
    state_labels: np.ndarray,
    state_boundaries: List[Tuple],
    n_samples: int,
    lt_series: Optional[pd.Series],
    fallback_bpm: float,
    sample_rate: int,
    params: Dict,
    measured_systole_t: Optional[np.ndarray] = None,
    measured_systole_dur: Optional[np.ndarray] = None,
    measured_diastole_t: Optional[np.ndarray] = None,
    measured_diastole_dur: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, List[Tuple]]:
    """
    Fill every STATE_UNKNOWN run in *state_labels* with a scaled cardiac sequence.

    Strategy (simple, gap-first)
    ----------------------------
    For each gap [gap_lo, gap_hi):
      - Determine which state immediately precedes gap_lo. If it is S1, the gap must start
        with systole (we kept the S1 but cleared the rest). Otherwise, the gap starts with S1.
      - Generate forward from gap_lo by advancing a cursor, painting states back-to-back,
        and stopping exactly at gap_hi (no precomputed cycle boundaries).
      - Choose how many full cycles to pack into the gap and apply a single scale factor
        (±30% preferred) so the generated sequence exactly fills the gap.

    State segments represent durations [start, end). The metadata fields "s1" and "s2"
    are peak *center* indices used as anchors for downstream derivation and hover display;
    they are not the segment boundaries themselves.

    Rebuilt segments carry noise-repair metadata for the cardiac strip.
    Runs shorter than four samples remain unknown.
    """
    MAX_SCALE = 0.30
    SR = float(sample_rate)

    unknown_mask = (state_labels == STATE_UNKNOWN)
    if not np.any(unknown_mask):
        return state_labels, state_boundaries

    # Fast numpy run-length encoding
    padded = np.concatenate([[False], unknown_mask, [False]])
    diff   = np.diff(padded.astype(np.int8))
    starts = np.where(diff ==  1)[0]
    ends   = np.where(diff == -1)[0]
    gaps   = list(zip(starts.tolist(), ends.tolist()))

    new_segs: List[Tuple] = []

    for gap_lo, gap_hi in gaps:
        gap_width = gap_hi - gap_lo
        if gap_width <= 0:
            continue

        # Step A: determine which state precedes the gap (S1 => start at systole).
        start_after_s1 = (gap_lo > 0 and int(state_labels[gap_lo - 1]) == STATE_S1)

        # Find the "anchor" S1 peak index when the gap begins right after an S1 segment.
        anchor_s1_pk: Optional[int] = None
        if start_after_s1:
            for _seg in reversed(state_boundaries):
                if _seg[2] == "S1" and int(_seg[1]) == gap_lo and isinstance(_seg[3], dict) and "s1" in _seg[3]:
                    anchor_s1_pk = int(_seg[3]["s1"])
                    break

        # Read expected durations from BPM + measured curves at gap midpoint.
        t_mid  = (gap_lo + gap_hi) / 2.0 / SR
        bpm    = _bpm_at_time(t_mid, lt_series, fallback_bpm)
        ivs    = calculate_bpm_intervals(bpm, params)
        s1_sec, sys_sec, s2_sec, dia_sec = phase_durations(
            t_mid, bpm, ivs, measured_systole_t, measured_systole_dur, measured_diastole_t, measured_diastole_dur,
        )

        # Nominal (unscaled) phase lengths in samples.
        p0_s1  = max(1, int(round(s1_sec  * SR)))
        p0_sys = max(1, int(round(sys_sec * SR)))
        p0_s2  = max(1, int(round(s2_sec  * SR)))
        p0_dia = max(1, int(round(dia_sec * SR)))
        cyc0   = p0_s1 + p0_sys + p0_s2 + p0_dia
        part0  = p0_sys + p0_s2 + p0_dia  # when gap starts after S1

        # Skip gaps that are too small to hold even one minimal phase sequence.
        if gap_width < 4:
            continue

        # Choose how many full cycles to pack in, with one global scale factor for the whole gap.
        # Pattern length = (partial? part0 : 0) + K * cyc0.
        best_K = -1
        best_scale = 1.0
        best_abs = 1e9
        base_len = part0 if start_after_s1 else 0
        k_center = max(0, round((gap_width - base_len) / cyc0))
        for K in range(max(0, k_center - 2), k_center + 3):
            pat0 = base_len + K * cyc0
            if pat0 <= 0:
                continue
            sc = gap_width / float(pat0)
            abs_sc = abs(sc - 1.0)
            if abs_sc < best_abs:
                best_abs = abs_sc
                best_scale = sc
                best_K = K
        if best_K < 0:
            continue

        # Prefer staying within ±30% (if not, still proceed with closest).
        if abs(best_scale - 1.0) > MAX_SCALE:
            logging.warning(
                "Pass 3 rebuild: gap [%d, %d) scale %.1f%% exceeds ±30%% (K=%s).",
                gap_lo, gap_hi, (best_scale - 1.0) * 100.0, str(best_K),
            )

        # Scale phase lengths (integers) and paint forward with a cursor until gap_hi.
        def _scaled_phase_samples(sec_val: float) -> int:
            return max(1, int(round(float(sec_val) * SR * best_scale)))

        p_s1  = _scaled_phase_samples(s1_sec)
        p_sys = _scaled_phase_samples(sys_sec)
        p_s2  = _scaled_phase_samples(s2_sec)
        p_dia = _scaled_phase_samples(dia_sec)

        cursor = int(gap_lo)
        end = int(gap_hi)

        def emit(lo, hi, phase, **anchors):
            if hi <= lo:
                return
            new_segs.append((lo, hi, phase, {
                **anchors,
                "rebuild_source": "noise_repair",
                "reasoning": _pass3_rebuild_reasoning(phase, ivs, sample_rate, lo, hi),
            }))
            state_labels[lo:hi] = STATE_LABELS_ENCODING[phase]

        # A retained S1 needs only the rest of its cycle. Subsequent cycles are complete.
        while cursor < end:
            if start_after_s1:
                s1 = anchor_s1_pk if anchor_s1_pk is not None else cursor
                start_after_s1 = False
            else:
                s1 = cursor
                cursor = min(end, cursor + p_s1)
                emit(s1, cursor, "S1", s1=s1)
            s2 = min(end, cursor + p_sys)
            dia = min(end, s2 + p_s2)
            next_s1 = dia + p_dia
            # Absorb rounding leftovers so they cannot create a sliver S1.
            if end - next_s1 < (p_s1 + p_sys + p_s2 + p_dia) // 2:
                next_s1 = end
            emit(cursor, s2, "systole", s1=s1, s2=s2)
            emit(s2, dia, "S2", s1=s1, s2=s2)
            emit(dia, next_s1, "diastole", s1=s1, s2=s2, s1_next=next_s1)
            cursor = next_s1

    if not new_segs:
        return state_labels, state_boundaries

    combined = state_boundaries + new_segs
    combined.sort(key=lambda t: t[0])
    return state_labels, combined


# ─────────────────────────────────────────────────────────────────────────────
# S2 seeding from Pass 2 pairs and pre-correction boundary snapshot
# ─────────────────────────────────────────────────────────────────────────────

def _seed_s2_from_pass2_pairs(
    s1_list: List[int],
    s1_s2_pairs: List[Tuple[int, int]],
    lt_series: Optional[pd.Series],
    fallback_bpm: float,
    sample_rate: int,
    params: Dict,
    n_samples: int,
) -> List[int]:
    """
    Build the initial s2_events list from Pass 2's acoustically-detected S1→S2 (systole) pairs.

    For each beat (s1_list[j] → s1_list[j+1]):
    - If Pass 2 paired an S2 with this S1 and it falls inside the RR window, use it.
    - Otherwise fall back to BPM-nominal ejection time (lone S1, missed S2, etc.).
    """
    pair_map: Dict[int, int] = {int(s1): int(s2) for s1, s2 in (s1_s2_pairs or [])}
    s2_events: List[int] = []
    for j in range(len(s1_list) - 1):
        s1 = int(s1_list[j])
        s1_next = int(s1_list[j + 1])
        if s1_next <= s1:
            s2_events.append(s1)
            continue
        s2_p2 = pair_map.get(s1)
        if s2_p2 is not None and s1 < int(s2_p2) < s1_next:
            s2_events.append(int(s2_p2))
        else:
            t_s1 = s1 / float(sample_rate)
            bpm = _bpm_at_time(t_s1, lt_series, fallback_bpm)
            ivs = calculate_bpm_intervals(bpm, params)
            s2_pred = int(round(s1 + float(ivs.get("s1_s2_nominal", 0.30)) * sample_rate))
            s2_events.append(int(max(s1 + 1, min(s2_pred, s1_next - 1))))
    return s2_events


def _build_state_boundaries_before_from_cycles(
    s1_list: List[int],
    s2_events: List[int],
    s1_half: int,
    s2_half: int,
    n_samples: int,
) -> List[Tuple]:
    """Initial S1/systole/S2/diastole boundary list (no transient edge detection)."""
    state_boundaries_before: List[Tuple] = []
    for i in range(len(s1_list) - 1):
        s1 = int(s1_list[i])
        s1_next = int(s1_list[i + 1])
        if s1_next <= s1:
            continue
        s2 = int(max(s1 + 1, min(
            int(s2_events[i]) if i < len(s2_events) else s1,
            s1_next - 1,
        )))
        s1_start, s1_end, s2_start, s2_end = _paint_state_boundaries(
            s1, s2, s1_next, s1_half, s2_half, n_samples,
            use_transient_detection=False,
        )
        if s1_end > s1_start:
            state_boundaries_before.append((s1_start, s1_end, "S1", {"s1": s1}))
        if s2_start > s1_end:
            state_boundaries_before.append((s1_end, s2_start, "systole", {"s1": s1, "s2": s2}))
        if s2_end > s2_start:
            state_boundaries_before.append((s2_start, s2_end, "S2", {"s2": s2}))
        if s1_next > s2_end:
            state_boundaries_before.append((s2_end, s1_next, "diastole", {"s2": s2, "s1_next": s1_next}))
    return state_boundaries_before


# ─────────────────────────────────────────────────────────────────────────────
# Main entry point
# ─────────────────────────────────────────────────────────────────────────────

def run_pass3_correction(
    s1_peaks: np.ndarray,
    all_raw_peaks: np.ndarray,
    analysis_data: AnalysisData,
    audio_envelope: np.ndarray,
    sample_rate: int,
    params: Dict,
    wav_file_path: Optional[str] = None,
) -> Tuple[np.ndarray, Dict]:
    """
    Pass 3: dense per-sample cardiac-state timeline from Pass 2 peaks and pairs.

    Mutates and returns analysis_data with keys:
      pass3_state_labels, pass3_state_labels_encoding,
      pass3_state_boundaries, pass3_state_boundaries_before,
      pass3_corrections (empty), pass3_cycle_diagnostics (empty),
      pass3_spectral_context (None),
      pass3_noise_unreliable_windows_samples (when noise_event_segments exist).
      When pass3_enable_noise_repair: labels in HF windows may be cleared and rebuilt.
      pass3_calculate_large_gaps: collect optional gap diagnostics for HTML.
      pass3_calculate_noisy_regions: HTML noise strip prefers pass3_noise_unreliable_windows_samples
      when set (see plotting).
    """
    if "peak_classifications" not in analysis_data or analysis_data["peak_classifications"] is None:
        analysis_data["peak_classifications"] = {}
    if "s1_s2_pairs" not in analysis_data:
        analysis_data["s1_s2_pairs"] = []

    peaks_out = np.asarray(s1_peaks)
    if len(peaks_out) < 2:
        return peaks_out, analysis_data

    n_samples = int(len(audio_envelope))
    if n_samples <= 0:
        return peaks_out, analysis_data

    state_labels = np.full(n_samples, STATE_DIASTOLE, dtype=np.int8)

    # ── Read params ──────────────────────────────────────────────────────────
    s1_window_ms = float(param(params, "pass3_state_s1_window_ms"))
    s2_window_ms = float(param(params, "pass3_state_s2_window_ms"))
    s1_half = max(1, int(round(0.5 * s1_window_ms * sample_rate / 1000.0)))
    s2_half = max(1, int(round(0.5 * s2_window_ms * sample_rate / 1000.0)))

    edge_alpha  = float(param(params, "pass3_state_edge_alpha"))
    edge_n_exp  = float(param(params, "pass3_state_edge_n_exp"))
    s1_min_half = max(1, int(round(float(param(params, "s1_min_sec")) * 0.5 * sample_rate)))
    s1_max_half = max(1, int(round(float(param(params, "s1_max_sec")) * 0.5 * sample_rate)))
    s2_min_half = max(1, int(round(float(param(params, "s2_min_sec")) * 0.5 * sample_rate)))
    s2_max_half = max(1, int(round(float(param(params, "s2_max_sec")) * 0.5 * sample_rate)))

    fallback_bpm = 80.0
    try:
        rr_arr = np.diff(peaks_out) / float(sample_rate)
        rr_arr = rr_arr[np.isfinite(rr_arr) & (rr_arr > 0)]
        if len(rr_arr) > 0:
            fb = float(60.0 / np.median(rr_arr))
            if np.isfinite(fb) and fb > 0:
                fallback_bpm = fb
    except Exception:
        pass

    s1_list = sorted(list(dict.fromkeys(
        [int(x) for x in peaks_out.tolist() if 0 <= int(x) < n_samples]
    )))

    noise_segs_raw = analysis_data.get("noise_event_segments") or []
    noise_ivs_pass3: List[Tuple[int, int]] = []
    if noise_segs_raw:
        noise_ivs_pass3 = _noise_sample_intervals(noise_segs_raw, sample_rate, n_samples)
        analysis_data["pass3_noise_unreliable_windows_samples"] = [
            {"start_sample": int(lo), "end_sample": int(hi)} for lo, hi in noise_ivs_pass3
        ]
    logging.info(
        "Pass 3: HF-noise from pipeline — raw noise_event_segments=%d, sample intervals [lo,hi)=%d.",
        len(noise_segs_raw),
        len(noise_ivs_pass3),
    )

    # Build the BPM prior from clean RR intervals (exclude any S1→S1 that intersects HF noise).
    # If we can't build it (too few clean intervals), Pass 3 falls back to fallback_bpm.
    lt_pass3 = _build_lt_bpm_series_from_clean_rr(
        peaks_out,
        noise_ivs_pass3,
        sample_rate,
        n_samples,
        params=params,
    )

    _bpm_prior_t, _bpm_prior = dense_raster(
        lt_pass3.index.values if lt_pass3 is not None else [],
        lt_pass3.values if lt_pass3 is not None else [],
        n_samples, sample_rate, fallback_bpm=fallback_bpm,
    )
    analysis_data["pass3_bpm_prior_times"] = _bpm_prior_t
    analysis_data["pass3_bpm_prior"] = _bpm_prior

    # ── S2 placement: Pass 2 pair seed → nominal fallback (_rebuild_s2_events) ─
    _pairs = analysis_data.get("s1_s2_pairs") or []
    s2_seed = _seed_s2_from_pass2_pairs(
        s1_list, _pairs, lt_pass3, fallback_bpm, sample_rate, params, n_samples,
    )
    _pair_set = {int(s1) for s1, _ in _pairs}
    learned_phase = bool(analysis_data.get("s1_classifier_applied"))
    if learned_phase:
        # An estimated S2 needs space for diastole before the next measured S1.
        min_diastole = round(float(param(params, "min_diastole_sec")) * sample_rate)
        for j, (start, end) in enumerate(zip(s1_list, s1_list[1:])):
            if start not in _pair_set:
                reserve = min(min_diastole, (end - start) // 2)
                s2_seed[j] = min(s2_seed[j], end - reserve)
    logging.info(
        "Pass 3 Step 1: seeded %d beats from Pass 2 pairs (%d paired, %d BPM fallback).",
        len(s1_list),
        sum(1 for s in s1_list if s in _pair_set),
        sum(1 for s in s1_list if s not in _pair_set),
    )

    s2_events = _rebuild_s2_events(
        s1_list, lt_pass3, fallback_bpm, sample_rate, params, seed_s2_events=s2_seed,
    )

    # ── Before-correction snapshot for HTML before/after visualization ────────
    state_boundaries_before = _build_state_boundaries_before_from_cycles(
        s1_list, s2_events, s1_half, s2_half, n_samples,
    )

    corrections: List[Dict[str, Any]] = []
    cycle_diagnostics: List[Dict[str, Any]] = []

    peaks_out = np.asarray(s1_list, dtype=np.int64)

    noise_ivs_final: List[Tuple[int, int]] = list(noise_ivs_pass3)

    # ── Debug lookup tables for reasoning payload ─────────────────────────────
    _sr_f = float(sample_rate)
    _before_s2_by_s1:   Dict[int, int] = {}
    _s2_to_s1_before:   Dict[int, int] = {}
    _before_s1next_by_s1: Dict[int, int] = {}
    for _bs, _be, _bst, _bm in state_boundaries_before:
        if _bst == "systole":
            _s1k = _bm.get("s1")
            _s2k = _bm.get("s2")
            if _s1k is not None and _s2k is not None:
                _before_s2_by_s1[int(_s1k)] = int(_s2k)
                _s2_to_s1_before[int(_s2k)] = int(_s1k)
        elif _bst == "diastole":
            _s2k = _bm.get("s2")
            _s1nk = _bm.get("s1_next")
            if _s2k is not None and _s1nk is not None:
                _par = _s2_to_s1_before.get(int(_s2k))
                if _par is not None:
                    _before_s1next_by_s1[_par] = int(_s1nk)

    _corrs_by_s1: Dict[int, List[Dict]] = {}
    for _c in corrections:
        _ck = _c.get("s1") if _c.get("s1") is not None else _c.get("s1_prev")
        if _ck is not None:
            _corrs_by_s1.setdefault(int(_ck), []).append(_c)

    _all_corr_sorted = sorted(
        [(float(_c.get("s1", _c.get("s1_prev", 0))) / _sr_f, _c) for _c in corrections],
        key=lambda x: x[0],
    )
    _SHIFT_THRESH_SAMP = int(0.020 * sample_rate)

    # ── Paint final state timeline ────────────────────────────────────────────
    state_labels[:] = STATE_DIASTOLE
    state_boundaries: List[Tuple] = []
    # NOTE: we intentionally do not persist per-beat S2 indices; the state sequence
    # (labels + boundaries) is the canonical Pass 3 output.

    # Iterate every S1 peak. For all but the last, the next S1 peak terminates the
    # cycle. The last S1 peak has no successor, so end-of-file (n_samples) is the
    # terminus — this paints the final beat's S1/systole/S2/diastole, which a
    # range(len - 1) loop would drop, leaving the recording tail unlabeled in the
    # HTML cardiac strip.
    n_peaks = len(peaks_out)
    for i in range(n_peaks):
        s1     = int(peaks_out[i])
        is_last = (i + 1 >= n_peaks)
        s1_next = int(peaks_out[i + 1]) if not is_last else n_samples
        if s1_next <= s1:
            continue

        if i < len(s2_events):
            s2 = int(s2_events[i])
        else:
            # No Pass 2 seed for this beat (the final beat: s2_events has len - 1
            # entries) — place S2 from the BPM-nominal s1_s2 interval.
            t_s1 = s1 / _sr_f
            bpm  = _bpm_at_time(t_s1, lt_pass3, fallback_bpm)
            ivs  = calculate_bpm_intervals(bpm, params)
            s2_pred = int(round(s1 + float(ivs.get("s1_s2_nominal", 0.30)) * _sr_f))
            s2 = int(max(s1 + 1, min(s2_pred, s1_next - 1)))
        s2 = int(max(s1 + 1, min(s2, s1_next - 1)))

        s1_start, s1_end, s2_start, s2_end = _paint_state_boundaries(
            s1, s2, s1_next, s1_half, s2_half, n_samples,
            audio_envelope=audio_envelope,
            edge_alpha=edge_alpha, edge_n_exp=edge_n_exp,
            min_s1_half=s1_min_half, max_s1_half=s1_max_half,
            min_s2_half=s2_min_half, max_s2_half=s2_max_half,
            use_transient_detection=True,
        )

        if learned_phase:
            # The transient windows are independently measured. Limit facing edges
            # at the midpoint so adjacent sounds retain distinct intervening states.
            if i:
                s1_start = max(s1_start, (s2_events[i - 1] + s1) // 2 + 1)
            midpoint = (s1 + s2) // 2
            s1_end = min(s1_end, max(s1 + 1, midpoint))
            s2_start = max(s2_start, min(s2, midpoint + 1))
            if not is_last:
                s2_end = min(s2_end, max(s2 + 1, (s2 + s1_next) // 2))

        _t_s1_r = s1 / _sr_f
        _bpm_r = _bpm_at_time(_t_s1_r, lt_pass3, fallback_bpm)
        _ivs_r  = calculate_bpm_intervals(_bpm_r, params)
        _bef_s2    = _before_s2_by_s1.get(s1)
        _bef_s1nxt = _before_s1next_by_s1.get(s1)
        _direct    = _corrs_by_s1.get(s1, [])
        _cascade   = None
        for _ct, _cc in _all_corr_sorted:
            if _ct >= _t_s1_r - 0.010:
                break
            if _cc not in _direct:
                _cascade = _cc

        _reasoning = _build_reasoning_payload(
            s1, s1_start, s1_end, s2, s2_start, s2_end, s1_next,
            _ivs_r, _direct, _cascade, _bef_s2, _bef_s1nxt,
            _sr_f, _SHIFT_THRESH_SAMP,
            hover_debug_geometry=True,
            hover_s1_s2_pairs=_pairs,
            hover_s1_half=s1_half,
            hover_s2_half=s2_half,
            hover_n_samples=n_samples,
        )

        if s1_end > s1_start:
            state_labels[s1_start:s1_end] = STATE_S1
            state_boundaries.append(
                (s1_start, s1_end, "S1", {"s1": s1, "reasoning": _reasoning["S1"]}),
            )
        if s2_start > s1_end:
            state_labels[s1_end:s2_start] = STATE_SYSTOLE
            state_boundaries.append(
                (s1_end, s2_start, "systole", {"s1": s1, "s2": s2, "reasoning": _reasoning["systole"]}),
            )
        if s2_end > s2_start:
            state_labels[s2_start:s2_end] = STATE_S2
            state_boundaries.append(
                (s2_start, s2_end, "S2", {"s1": s1, "s2": s2, "reasoning": _reasoning["S2"]}),
            )

        # Diastole runs to the next S1. For the final beat there is no next S1, so
        # cap it at ~1.5× the BPM-expected diastole: this still reaches end-of-file
        # when the recording stops shortly after the last beat, but prevents long
        # trailing silence from injecting a huge bogus diastole into the
        # measured-phase / HRV series.
        if is_last:
            _dia_nominal = float(_ivs_r.get("s2_s1_nominal", 0.40))
            dia_end = min(n_samples, s2_end + int(round(1.5 * _dia_nominal * _sr_f)))
        else:
            dia_end = s1_next
        if dia_end > s2_end:
            state_labels[s2_end:dia_end] = STATE_DIASTOLE
            state_boundaries.append(
                (s2_end, dia_end, "diastole", {
                    "s1": s1, "s2": s2, "s1_next": dia_end, "reasoning": _reasoning["diastole"],
                }),
            )

    # ── Phase decision: decide S1/S2 once, here, on the stable Beats ──
    # Only the heuristic fallback needs a phase decision before noise repair.
    if not learned_phase:
        try:
            state_labels, state_boundaries, _n_phase = _pass3_decide_phase(
                state_labels, state_boundaries, sample_rate, params,
            )
            if _n_phase:
                corrections.append({"type": "phase_decision", "changed": int(_n_phase)})
        except Exception:
            logging.debug("Pass 3: phase decision failed", exc_info=True)

    # Diastole and S2 were painted up to s1_next (the next peak), but the next S1
    # starts before its peak; state_labels (last write wins) already gives those
    # samples to the S1, so make the boundary list agree. Done after the phase
    # decision, which reads the sounds as painted and itself drops duplicates.
    state_boundaries = _pass3_make_sequential(state_boundaries)

    curves = _phase_curves(state_boundaries, sample_rate, n_samples, noise_ivs_final, params)
    for key, values in curves.items():
        analysis_data[f"pass3_measured_phase_before_repair_{key}"] = values

    repair = bool(noise_ivs_final and param(params, "pass3_enable_noise_repair"))
    if repair and learned_phase and _frequent_s1_noise_overlap(state_boundaries, noise_ivs_final, n_samples):
        repair = False
        analysis_data["pass3_noise_repair_skipped"] = "frequent S1 overlap"

    if repair:
        state_labels, state_boundaries = _pass3_clear_states_in_hf_noise(
            state_labels, state_boundaries, noise_ivs_final, n_samples,
        )
        state_labels, state_boundaries = _pass3_rebuild_unknown_runs(
            state_labels, state_boundaries, n_samples,
            (_bpm_prior_t, _bpm_prior),
            fallback_bpm, sample_rate, params,
            measured_systole_t=curves["systole_times"],
            measured_systole_dur=curves["systole"],
            measured_diastole_t=curves["diastole_times"],
            measured_diastole_dur=curves["diastole"],
        )
        curves = _phase_curves(state_boundaries, sample_rate, n_samples, noise_ivs_final, params)

    # The final timeline determines downstream S1 peaks, including any noise repairs.
    _s1_from_states = sorted({
        int(seg[3]["s1"])
        for seg in state_boundaries
        if seg[2] == "S1" and isinstance(seg[3], dict) and "s1" in seg[3]
    })
    if _s1_from_states:
        peaks_out = np.asarray(_s1_from_states, dtype=np.int64)

    for key, values in curves.items():
        analysis_data[f"pass3_measured_phase_final_{key}"] = values
        analysis_data[f"pass3_measured_{key}"] = values

    if param(params, "pass3_calculate_large_gaps"):
        analysis_data.update(gap_diagnostics(
            state_boundaries, audio_envelope, sample_rate, (_bpm_prior_t, _bpm_prior),
            fallback_bpm, params, curves, analysis_data.get("dynamic_noise_floor_series"),
        ))

    analysis_data["pass3_state_labels"]          = state_labels
    analysis_data["pass3_state_labels_encoding"] = dict(STATE_LABELS_ENCODING)
    analysis_data["pass3_state_boundaries"]        = state_boundaries
    analysis_data["pass3_state_boundaries_before"] = state_boundaries_before
    analysis_data["pass3_corrections"]    = corrections
    analysis_data["pass3_cycle_diagnostics"] = cycle_diagnostics

    analysis_data["pass3_spectral_context"] = None

    logging.info(
        "Pass 3: corrected peaks=%d, state timeline n=%d samples, %d cycles, %d corrections.",
        int(len(peaks_out)), n_samples,
        max(0, len(peaks_out) - 1),
        int(len(corrections)),
    )
    return peaks_out, analysis_data
