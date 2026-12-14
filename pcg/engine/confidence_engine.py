"""Peak pairing confidence model for S1/S2 classification."""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional, Any, NamedTuple
from .config import param
from .peak_utils import (
    _RHYTHM_DEVIATION_XPOINTS,
    _RHYTHM_SCORE_YPOINTS,
    _AMPLITUDE_RATIO_XPOINTS,
    _AMPLITUDE_SCORE_YPOINTS,
)


# ─────────────────────────────────────────────────────────────────────────────
# AnalysisState — mutable state carried through the classification loop
# ─────────────────────────────────────────────────────────────────────────────

class PairResult(NamedTuple):
    """The decision and score are independent of the optional diagnostic text."""
    accepted: bool
    confidence: float
    steps: List[Dict[str, Any]]
    prominence: Dict[str, Any]


@dataclass
class AnalysisState:
    """Per-pass decisions and rhythm history. Peak measurements are shared across passes."""
    noise_floor_values: np.ndarray
    peak_prominence_detail_cache: Dict[int, Dict[str, Any]]
    all_peaks: np.ndarray
    long_term_bpm: float
    analysis_data: Dict[str, Any] = field(default_factory=dict)
    candidate_beats: List[int] = field(default_factory=list)
    paired_s2: Dict[int, int] = field(default_factory=dict)  # Ordered by accepted S1 sample.
    peak_classifications: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    long_term_bpm_history: List[Tuple[float, float]] = field(default_factory=list)
    loop_idx: int = 0
    consecutive_noise: int = 0
    pair_history: List[Tuple[float, float]] = field(default_factory=list)  # (systole seconds, S1/S2 prominence)
    recent_s1_outcomes: List[Tuple[float, bool]] = field(default_factory=list)  # (seconds, paired)

    def prominence(self, index: int) -> float:
        return float(self.peak_prominence_detail_cache[index]["prominence"])

    def accept_pair(self, s1, s2, sample_rate, params):
        self.candidate_beats.append(s1)
        self.paired_s2[int(s1)] = int(s2)
        ratio = self.prominence(s1) / (self.prominence(s2) + 1e-9)
        self.pair_history.append(((s2 - s1) / sample_rate, ratio))
        count = max(param(params, "contractility_expected_history_count"), param(params, "s1_s2_expected_history_count"))
        del self.pair_history[:-count]
        self.consecutive_noise = 0

    def expected_from_pairs(self, params, *, contractility=False):
        """Use the recent trimmed mean once at least half the requested window is available."""
        prefix = "contractility" if contractility else "s1_s2"
        count = param(params, prefix + "_expected_history_count")
        if not param(params, prefix + "_expected_use_history") or len(self.pair_history) < max(1, count // 2):
            return None
        recent = self.pair_history[-count:]
        values = np.array([ratio if contractility else interval for interval, ratio in recent])
        if len(values) > 2:
            values = np.sort(values)[1:-1]
        return float(np.mean(values))

    def prominence_penalty(self, index, params, *, paired):
        """Both scoring paths compare S1 against the recent 80th percentile."""
        if len(self.candidate_beats) < 5:
            return None
        window = 50 if paired else 20
        reference = np.percentile([self.prominence(i) for i in self.candidate_beats[-window:]], 80)
        if paired and reference <= 0:
            return None
        minimum = param(params, "paired_s1_min_prominence_ratio" if paired else "lone_s1_min_prominence_ratio")
        current = self.prominence(index)
        ratio = current / (reference + 1e-9)
        if not ratio < minimum:
            return None
        # Preserve the original paired score at the threshold.
        factor = float(np.clip(ratio / (minimum + 1e-9 if paired else minimum), 0.0, 1.0))
        return factor, f"{current:.3f} < {minimum:.1f}× reference ({reference:.3f}) → ×{factor:.2f}"


# ---------------------------------------------------------------------------
# ─────────────────────────────────────────────────────────────────────────────
# Interval / timing helpers
# ─────────────────────────────────────────────────────────────────────────────

def calculate_bpm_intervals(bpm: float, params: Dict) -> Dict[str, float]:
    """
    Given a BPM value, computes key timing intervals (in seconds) implied by that rate.

    Returns a dictionary with:
      - 'rr_interval'         : full S1→S1 (R-R) interval
      - 's1_s2_min'           : minimum plausible S1→S2 (systole) interval
      - 's1_s2_nominal'       : expected S1→S2 (Weissler: ET = ref_et - slope*(BPM - ref_bpm))
      - 's1_s2_max'           : maximum plausible S1→S2 interval (capped)
      - 's2_s1_nominal'       : nominal diastole (S2→next S1 = RR minus systole nominal)
      - 'diastole_min'        : minimum plausible diastole duration
      - 'diastole_max'        : maximum plausible diastole duration
      - 's1_min'              : minimum S1 acoustic event duration (BPM-independent)
      - 's1_nominal'          : nominal S1 acoustic event duration
      - 's1_max'              : maximum S1 acoustic event duration
      - 's2_min'              : minimum S2 acoustic event duration (BPM-independent)
      - 's2_nominal'          : nominal S2 acoustic event duration
      - 's2_max'              : maximum S2 acoustic event duration
      - 'min_feasible_cycle'  : smallest time that can hold one valid S1+systole+S2+diastole
    """
    # Guard against zero or negative BPM
    bpm = float(max(bpm, 1e-6))
    rr_interval = 60.0 / bpm

    min_frac = param(params, "min_s1_s2_interval_rr_fraction")
    min_abs = param(params, "min_s1_s2_interval_sec")
    cap_abs = param(params, "s1_s2_interval_cap_sec")

    s1_s2_min = max(rr_interval * min_frac, min_abs)

    # Weissler-style: ejection time shortens linearly with rising BPM
    ref_et_ms = param(params, "s1_s2_expected_weissler_ref_et_ms")
    ref_bpm = param(params, "s1_s2_expected_weissler_ref_bpm")
    slope = param(params, "s1_s2_expected_weissler_slope_ms_per_bpm")
    expected_et_ms = ref_et_ms - slope * (bpm - ref_bpm)
    s1_s2_nominal = np.clip(expected_et_ms / 1000.0, min_abs, cap_abs)

    s1_s2_max = min(cap_abs, max(s1_s2_nominal, s1_s2_min))
    s2_s1_nominal = max(0.0, rr_interval - s1_s2_nominal)

    # Diastole plausibility bounds (S2→next S1).
    # min: diastole can compress at high BPM but needs some filling time.
    # max: only relevant for dropout/gap detection (large multiples of nominal).
    diastole_min_frac = float(param(params, "min_diastole_nominal_frac"))
    diastole_max_frac = float(param(params, "max_diastole_nominal_frac"))
    diastole_min_abs = float(param(params, "min_diastole_sec"))
    diastole_min = max(diastole_min_abs, s2_s1_nominal * diastole_min_frac)
    diastole_max = s2_s1_nominal * diastole_max_frac

    # S1 and S2 acoustic event duration bounds — BPM-independent physiological constants.
    # These are how long the heart sound impulse itself lasts, not the inter-sound intervals.
    s1_min = float(param(params, "s1_min_sec"))
    s1_nominal = float(param(params, "s1_nominal_sec"))
    s1_max = float(param(params, "s1_max_sec"))
    s2_min = float(param(params, "s2_min_sec"))
    s2_nominal = float(param(params, "s2_nominal_sec"))
    s2_max = float(param(params, "s2_max_sec"))

    # Smallest span that can physically hold one complete cardiac cycle at minimum compression.
    min_feasible_cycle = s1_min + s1_s2_min + s2_min + diastole_min

    return {
        "rr_interval": rr_interval,
        "s1_s2_min": s1_s2_min,
        "s1_s2_nominal": s1_s2_nominal,
        "s1_s2_max": s1_s2_max,
        "s2_s1_nominal": s2_s1_nominal,
        "diastole_min": diastole_min,
        "diastole_max": diastole_max,
        "s1_min": s1_min,
        "s1_nominal": s1_nominal,
        "s1_max": s1_max,
        "s2_min": s2_min,
        "s2_nominal": s2_nominal,
        "s2_max": s2_max,
        "min_feasible_cycle": min_feasible_cycle,
    }


def update_long_term_bpm(new_rr_sec: float, current_long_term_bpm: float, params: Dict) -> float:
    """Updates the long-term BPM belief from a new R-R interval. Only used when no pass 1 BPM prior (e.g. pass 1 run)."""
    instant_bpm = 60.0 / new_rr_sec
    lr = param(params, "bpm_belief_learning_rate")
    max_change_per_beat = param(params, "bpm_belief_max_change_per_beat")
    target_bpm = ((1 - lr) * current_long_term_bpm) + (lr * instant_bpm)
    max_change = max_change_per_beat * new_rr_sec
    proposed_change = target_bpm - current_long_term_bpm
    limited_change = np.clip(proposed_change, -max_change, max_change)
    new_bpm = current_long_term_bpm + limited_change
    return max(params['min_bpm'], min(new_bpm, params['max_bpm']))


# ---------------------------------------------------------------------------
# ─────────────────────────────────────────────────────────────────────────────
# Contractility confidence model — S1/S2 prominence ratio vs. expected
# ─────────────────────────────────────────────────────────────────────────────

def _contractility_expected_ratio_bpm(bpm: float, params: Dict) -> float:
    """Expected S1/S2 ratio from BPM using a power curve (non-linear; steep rise at low BPM then flatter)."""
    bpm_min = param(params, "contractility_bpm_min")
    bpm_max = param(params, "contractility_bpm_max")
    low_ratio = param(params, "contractility_low_ratio")
    high_ratio = param(params, "contractility_high_ratio")
    exponent = param(params, "contractility_power_exponent")
    bpm_clipped = np.clip(bpm, bpm_min, bpm_max)
    t = (bpm_clipped - bpm_min) / max(bpm_max - bpm_min, 1e-9)
    return low_ratio + (high_ratio - low_ratio) * (t ** exponent)


def _pair_adjustment(value, expected, low, high, minimum, maximum, boost, penalty):
    """Return (boost, penalty) for a measurement relative to its expected value.

    The boost peaks at the expected value and reaches zero at low and high.
    Beyond those points the penalty rises to its cap at minimum and maximum.
    """
    def ramp(distance, span):
        return float(np.clip(distance / span, 0, 1)) if span > 1e-9 else 0.0

    if value < minimum:
        return 0.0, penalty
    if value < low:
        return 0.0, penalty * ramp(low - value, low - minimum)
    if value <= high:
        if value <= expected:
            return boost * ramp(value - low, expected - low), 0.0
        return boost * ramp(high - value, high - expected), 0.0
    if value <= maximum:
        return 0.0, penalty * ramp(value - high, maximum - high)
    return 0.0, penalty


def adjust_confidence_with_contractility(
    base_confidence: float,
    s1_prominence: float,
    s2_prominence: float,
    bpm: float,
    params: Dict,
    state: Optional[AnalysisState] = None,
    current_time_sec: Optional[float] = None,
) -> Tuple[float, Dict[str, Any]]:
    """
    Contractility / prominence adjustment. S1/S2 ratio; expected from history or BPM power curve.
    When contractility_expected_use_history is True, expected is blended by recent pair rate:
    pair_rate in last N sec → weight history; (1 - pair_rate) → weight BPM (so many Lone S1s → more BPM).
    Single deviation from expected: inside band → boost (tent); outside → penalty (linear ramp).

    Returns (updated_confidence, step_dict) where step_dict is a confidence_trace step.
    """
    # --- 1. Expected S1/S2: history vs BPM, blended by pair rate in last N seconds ---
    expected_ratio_bpm = _contractility_expected_ratio_bpm(bpm, params)
    expected_ratio_history = state.expected_from_pairs(params, contractility=True) if state else None
    if expected_ratio_history is not None:
        window_sec = param(params, "contractility_pair_rate_window_sec")
        pair_rate = 1.0
        if current_time_sec is not None:
            cutoff = current_time_sec - window_sec
            recent = [paired for t, paired in state.recent_s1_outcomes if t >= cutoff]
            if recent:
                pair_rate = sum(recent) / len(recent)
        expected_ratio = pair_rate * expected_ratio_history + (1.0 - pair_rate) * expected_ratio_bpm
        expected_source = f"blend: {pair_rate:.0%} history + {1 - pair_rate:.0%} BPM (pair rate in last {window_sec:.0f}s)"
    else:
        expected_ratio = expected_ratio_bpm
        expected_source = "BPM power curve"

    # --- 2. Measured S1/S2 prominence ratio ---
    actual_ratio = s1_prominence / (s2_prominence + 1e-9)

    # --- 3. Asymmetric piecewise-linear curve: L2, L1, R_exp, R1, R2 ---
    a_low = param(params, "contractility_zero_crossing_low")
    a_high = param(params, "contractility_zero_crossing_high")
    r_low = param(params, "contractility_penalty_ramp_fraction_low")
    r_high = param(params, "contractility_penalty_ramp_fraction_high")
    boost_max = param(params, "contractility_boost_max")
    penalty_max = param(params, "contractility_penalty_max")

    L2 = expected_ratio * (1.0 - r_low)
    L1 = expected_ratio * (1.0 - a_low)
    R1 = expected_ratio * (1.0 + a_high)
    R2 = expected_ratio * (1.0 + r_high)

    contractility_boost, contractility_penalty = _pair_adjustment(
        actual_ratio, expected_ratio, L1, R1, L2, R2, boost_max, penalty_max
    )

    confidence = base_confidence
    if contractility_boost > 0:
        confidence = min(1.0, confidence * (1.0 + contractility_boost))
    if contractility_penalty > 0:
        confidence = max(0.0, confidence * (1.0 - contractility_penalty))

    detail = (
        f"S1={s1_prominence:.3f}, S2={s2_prominence:.3f}, S1/S2={actual_ratio:.2f} "
        f"(expected {expected_ratio:.2f} from {expected_source})"
    )
    if contractility_boost > 0:
        detail += f", boost +{contractility_boost:.2f} (×{(1.0 + contractility_boost):.2f})"
    elif contractility_penalty > 0:
        detail += f", penalty -{contractility_penalty:.2f} (×{(1.0 - contractility_penalty):.2f})"

    return confidence, {"step": "Contractility", "detail": detail, "result": confidence}


# ─────────────────────────────────────────────────────────────────────────────
# Lone S1 gradient confidence — confidence score for isolated beats
# ─────────────────────────────────────────────────────────────────────────────

def _try_lone_s1_missed_beat_rhythm(
    actual_rr_backward_sec: float,
    expected_rr_sec: float,
    n_noise: int,
    params: Dict,
) -> Optional[Tuple[float, str]]:
    """
    If the k >= 1 raw peaks immediately before the current peak are all NOISE, treat k missed
    beats: expect span last_S1→current ≈ (k+1)× expected RR, score (span/(k+1)) vs expected RR.
    """
    tol = float(param(params, "lone_s1_missed_beat_tolerance_frac"))
    if expected_rr_sec <= 1e-12:
        return None

    if n_noise < 1:
        return None

    mult = float(n_noise + 1)
    target_span = mult * expected_rr_sec
    rel_err = abs(actual_rr_backward_sec - target_span) / target_span
    if rel_err > tol:
        return None

    effective_rr = actual_rr_backward_sec / mult
    rhythm_deviation_pct = abs(effective_rr - expected_rr_sec) / expected_rr_sec
    score = float(np.interp(rhythm_deviation_pct, _RHYTHM_DEVIATION_XPOINTS, _RHYTHM_SCORE_YPOINTS))
    reason = (
        f"Rhythm Fit (missed beat): {n_noise} consecutive noise peak(s) before current → expect "
        f"{mult:.0f}× RR; span {actual_rr_backward_sec:.3f}s ≈ {mult:.0f}× expected {expected_rr_sec:.3f}s "
        f"(tolerance {tol:.0%}) → effective interval {effective_rr:.3f}s (deviation {rhythm_deviation_pct:.0%}) "
        f"→ score {score:.2f}"
    )
    return score, reason


def calculate_lone_s1_confidence(
    current_peak_idx: int,
    last_s1_idx: int,
    expected_rr_sec: float,
    audio_envelope: np.ndarray,
    noise_floor_values: np.ndarray,
    sample_rate: int,
    params: Dict,
    consecutive_noise: int,
    next_next_peak_idx: Optional[int],
) -> Tuple[float, List[str]]:
    """
    Calculates a confidence score for a Lone S1 candidate based on a weighted average of
    its rhythmic timing and its amplitude consistency with the previous beat, and returns
    human-readable detail lines explaining the calculation.

    When the backward interval (last S1 → current) is poor, may use: (1) missed-beat recovery
    if consecutive raw peaks before current are noise and span ≈ (k+1)× expected RR for k misses;
    (2) forward interval (current → next-next peak) if the score is still zero.
    """
    # --- 1. Calculate Rhythmic Fit Score (backward: last S1 → current) ---
    actual_rr_backward_sec = (current_peak_idx - last_s1_idx) / sample_rate
    rhythm_deviation_pct = abs(actual_rr_backward_sec - expected_rr_sec) / expected_rr_sec

    # Piecewise-linear map: deviation fraction → confidence score.
    # 0 % off → 1.0, 15 % off → 0.8 (minor tolerance), 40 % off → 0.4, >=60 % off → 0.0.
    rhythm_score_bw = float(np.interp(rhythm_deviation_pct, _RHYTHM_DEVIATION_XPOINTS, _RHYTHM_SCORE_YPOINTS))
    rhythm_score = rhythm_score_bw
    rhythm_reason = (
        f"Rhythm Fit: interval {actual_rr_backward_sec:.3f}s vs expected {expected_rr_sec:.3f}s "
        f"(deviation {rhythm_deviation_pct:.0%}; map 0/15/40/60% → 1.00/0.80/0.40/0.00) "
        f"→ score {rhythm_score_bw:.2f} → {rhythm_score_bw:.2f}"
    )

    if consecutive_noise:
        missed = _try_lone_s1_missed_beat_rhythm(
            actual_rr_backward_sec, expected_rr_sec, consecutive_noise, params,
        )
        if missed is not None and missed[0] > rhythm_score:
            rhythm_score, rhythm_reason = missed

    if rhythm_score <= 0.0 and next_next_peak_idx is not None:
        forward = (next_next_peak_idx - current_peak_idx) / sample_rate
        deviation = abs(forward - expected_rr_sec) / expected_rr_sec
        rhythm_score = np.interp(deviation, _RHYTHM_DEVIATION_XPOINTS, _RHYTHM_SCORE_YPOINTS)
        if rhythm_score > 0:
            rhythm_reason = (
                f"Rhythm Fit (forward fallback): backward interval {actual_rr_backward_sec:.3f}s too far from expected "
                f"{expected_rr_sec:.3f}s → used forward interval {forward:.3f}s (current→next-next) "
                f"(deviation {deviation:.0%}) → score {rhythm_score:.2f}"
            )
        else:
            rhythm_reason += f"; forward fallback interval {forward:.3f}s also poor"

    # --- 2. Calculate Amplitude Fit Score ---
    last_s1_strength = max(0, audio_envelope[last_s1_idx] - noise_floor_values[last_s1_idx])
    current_peak_strength = max(0, audio_envelope[current_peak_idx] - noise_floor_values[current_peak_idx])
    amplitude_ratio = current_peak_strength / (last_s1_strength + 1e-9)

    # Piecewise-linear map: current/history amplitude ratio → confidence score.
    # A ratio near 1.0 means amplitude is consistent with recent history → full confidence.
    amplitude_score = np.interp(amplitude_ratio, _AMPLITUDE_RATIO_XPOINTS, _AMPLITUDE_SCORE_YPOINTS)
    amplitude_reason = (
        f"Amplitude Fit: strength ratio {amplitude_ratio:.2f}x "
        f"(map 0/0.4/0.7/1.0 → 0/0.4/0.7/1.0) → score {amplitude_score:.2f} → {amplitude_score:.2f}"
    )

    # --- 3. Combine Scores with Weights ---
    rhythm_weight = param(params, "lone_s1_rhythm_weight")
    amplitude_weight = param(params, "lone_s1_amplitude_weight")
    final_confidence = (rhythm_score * rhythm_weight) + (amplitude_score * amplitude_weight)

    reason_lines = [
        rhythm_reason,
        amplitude_reason,
        (
            f"Weighted Score: (Rhythm {rhythm_score:.2f}×{rhythm_weight:.2f}) + "
            f"(Amplitude {amplitude_score:.2f}×{amplitude_weight:.2f}) → combined → {final_confidence:.3f}"
        ),
    ]
    return final_confidence, reason_lines


# ---------------------------------------------------------------------------
# ─────────────────────────────────────────────────────────────────────────────
# State history helpers — per-beat outcome recording and history management
# ─────────────────────────────────────────────────────────────────────────────

def record_s1_outcome(state: AnalysisState, time_sec: float, was_paired: bool, params: Dict) -> None:
    """Record an S1 decision (paired or lone) and trim recent_s1_outcomes to the pair-rate window."""
    state.recent_s1_outcomes.append((time_sec, was_paired))
    window_sec = param(params, "contractility_pair_rate_window_sec")
    cutoff = time_sec - window_sec
    state.recent_s1_outcomes = [(t, p) for t, p in state.recent_s1_outcomes if t >= cutoff]


class PairingEngine:
    """
    Scores candidate S1→S2 (systole) pairs and returns a pairing decision plus debug context.

    This class is intentionally stateless (mostly stateless) with respect to the main analysis loop:
    it never mutates `AnalysisState` and instead relies on the caller (`PeakClassifier`)
    to own all state updates. This keeps the confidence model self-contained and
    easier to reason about in isolation.
    """

    def __init__(
        self,
        sample_rate: int,
        params: Dict,
        peak_bpm_time_sec: Optional[float],
        recovery_end_time_sec: Optional[float],
    ) -> None:
        self.sample_rate = sample_rate
        self.params = params
        self.peak_bpm_time_sec = peak_bpm_time_sec
        self.recovery_end_time_sec = recovery_end_time_sec

    def attempt_pair(
        self,
        state: AnalysisState,
        s1_candidate_idx: int,
        s2_candidate_idx: int,
        pairing_ratio: float,
        intervals: Dict[str, float],
    ) -> PairResult:
        """Score a proposed pair without updating the accepted beat history."""
        interval_sec = (s2_candidate_idx - s1_candidate_idx) / self.sample_rate
        bpm = state.long_term_bpm

        expected_s1_s2 = state.expected_from_pairs(self.params)
        if expected_s1_s2 is None:
            expected_s1_s2 = intervals["s1_s2_nominal"]
            expected_s1_s2_source = "BPM"
        else:
            count = param(self.params, "s1_s2_expected_history_count")
            expected_s1_s2_source = f"past {len(state.pair_history[-count:])} pairs"
        short_cutoff = expected_s1_s2 * param(self.params, "interval_v_short_ramp_end_fraction")
        long_reject = expected_s1_s2 * param(self.params, "interval_v_long_reject_fraction")

        if interval_sec < short_cutoff:
            implied_total_cycle = interval_sec * 2.0
            implied_bpm = 60.0 / implied_total_cycle if implied_total_cycle > 0 else float('inf')
            detail = (
                f"Systole (S1→S2) interval {interval_sec:.3f}s < short cutoff {short_cutoff:.3f}s "
                f"(expected {expected_s1_s2:.3f}s @ {bpm:.0f} BPM; implies {implied_bpm:.0f} BPM)"
            )
            return PairResult(False, 0.0, [{"step": "Interval Reject", "detail": detail, "result": 0.0}], {})

        if interval_sec >= long_reject:
            detail = (
                f"Systole (S1→S2) interval {interval_sec:.3f}s >= long reject {long_reject:.3f}s "
                f"(expected {expected_s1_s2:.3f}s @ {bpm:.0f} BPM)"
            )
            return PairResult(False, 0.0, [{"step": "Interval Reject", "detail": detail, "result": 0.0}], {})

        steps: List[Dict[str, Any]] = []

        # --- Base confidence: neutral starting point (contractility handled by prominence adjustment) ---
        base_confidence = 0.60
        steps.append({"step": "Base", "detail": "starting confidence", "result": base_confidence})

        # --- RR vs BPM penalty (penalty only) ---
        # If the proposed S1 would create an implausible R-R interval vs the current BPM belief,
        # penalize pairing confidence. This helps avoid pairing when the "S1 candidate" is actually noise.
        confidence = base_confidence
        if state.candidate_beats:
            last_s1_idx = state.candidate_beats[-1]
            expected_rr_sec = float(intervals.get("rr_interval", 0.0))
            observed_rr_sec = (s1_candidate_idx - last_s1_idx) / self.sample_rate
            if expected_rr_sec > 1e-9 and observed_rr_sec > 0:
                rr_deviation_frac = abs(observed_rr_sec - expected_rr_sec) / expected_rr_sec
                # Allow a small dead zone: no penalty for deviations ≤ 5%; ramp starts beyond that.
                rr_deviation_for_penalty = max(0.0, rr_deviation_frac - 0.05)
                rr_score = float(np.interp(rr_deviation_for_penalty, _RHYTHM_DEVIATION_XPOINTS, _RHYTHM_SCORE_YPOINTS))
                rr_penalty_max = float(param(self.params, "pairing_rr_penalty_max"))
                rr_penalty = rr_penalty_max * float(np.clip(1.0 - rr_score, 0.0, 1.0))
                if rr_penalty > 0:
                    confidence *= max(0.0, 1.0 - rr_penalty)
                    steps.append({
                        "step": "RR vs BPM",
                        "detail": (
                            f"{observed_rr_sec:.3f}s vs {expected_rr_sec:.3f}s "
                            f"(deviation {rr_deviation_frac:.0%}) → -{rr_penalty:.2f} (×{(1.0 - rr_penalty):.2f})"
                        ),
                        "result": confidence,
                    })

        # --- Contractility / prominence-based adjustment (S1 vs S2) ---
        s1_details = state.peak_prominence_detail_cache[s1_candidate_idx]
        s2_details = state.peak_prominence_detail_cache[s2_candidate_idx]
        s1_prominence = s1_details["prominence"]
        s2_prominence = s2_details["prominence"]

        shared_s1_right_s2_left = (
            s1_details.get("right_trough_idx") is not None
            and s2_details.get("left_trough_idx") is not None
            and s1_details["right_trough_idx"] == s2_details["left_trough_idx"]
        )
        prominence_context = {
            "s1": dict(s1_details),
            "s2": dict(s2_details),
            "shared_s1_right_s2_left": shared_s1_right_s2_left,
        }

        # --- Contractility model based on S1/S2 prominence ratio ---
        current_time_sec = s1_candidate_idx / self.sample_rate
        confidence, contractility_step = adjust_confidence_with_contractility(
            confidence,
            s1_prominence,
            s2_prominence,
            bpm,
            self.params,
            state=state,
            current_time_sec=current_time_sec,
        )
        steps.append(contractility_step)

        penalty = state.prominence_penalty(s1_candidate_idx, self.params, paired=True)
        if penalty is not None:
            factor, detail = penalty
            confidence *= factor
            steps.append({"step": "Abs. S1 Prominence", "detail": detail, "result": confidence})

        # --- V-shaped interval: linear boost when close to expected, linear penalty outside the boost zone ---
        # Hard cutoffs already applied above.
        v_penalty_max = param(self.params, "interval_v_penalty_max")
        v_boost_max = param(self.params, "interval_v_boost_max")
        zero_crossing_fraction = param(self.params, "interval_zero_crossing_fraction")
        long_ramp_end = expected_s1_s2 * param(self.params, "interval_v_long_ramp_end_fraction")
        left_ramp_start = expected_s1_s2 * (1.0 - zero_crossing_fraction)   # below this: left penalty ramp
        right_ramp_start = expected_s1_s2 * (1.0 + zero_crossing_fraction)  # above this: right penalty ramp

        interval_v_boost, interval_v_penalty = _pair_adjustment(
            interval_sec, expected_s1_s2, left_ramp_start, right_ramp_start,
            short_cutoff, long_ramp_end, v_boost_max, v_penalty_max,
        )

        # Always show actual vs expected interval on hover (even when no penalty/boost)
        interval_base_detail = f"{interval_sec:.3f}s (expected {expected_s1_s2:.3f}s from {expected_s1_s2_source})"
        if interval_v_penalty > 0:
            confidence *= max(0.0, 1.0 - interval_v_penalty)
            steps.append({
                "step": "Systole (S1→S2) interval",
                "detail": f"{interval_base_detail}. Too far → -{interval_v_penalty:.2f} (×{(1.0 - interval_v_penalty):.2f})",
                "result": confidence,
            })
        elif interval_v_boost > 0:
            confidence = min(1.0, confidence * (1.0 + interval_v_boost))
            steps.append({
                "step": "Systole (S1→S2) interval",
                "detail": f"{interval_base_detail}. Near expected → +{interval_v_boost:.2f} (×{(1.0 + interval_v_boost):.2f})",
                "result": confidence,
            })
        else:
            steps.append({"step": "Systole (S1→S2) interval", "detail": f"{interval_base_detail} → no change", "result": confidence})

        # --- Forward-Looking Contextual Penalty ---
        # If pairing systole (S1→S2) causes the next S2→S1 transition to be implausible, penalize it.
        # Guardrail: only trust this check if the "next S1" peak is strong enough to be
        # a plausible beat; otherwise it may just be noise and should not veto the pair.
        if state.loop_idx + 2 < len(state.all_peaks):
            next_next_peak_idx = state.all_peaks[state.loop_idx + 2]
            next_s1_prominence = state.prominence(next_next_peak_idx)

            if s2_prominence > 1e-9 and next_s1_prominence > 1e-9:
                noise_thresh = param(self.params, "noise_prominence_threshold")
                if next_s1_prominence >= s2_prominence * noise_thresh:
                    # Next peak is strong enough to evaluate; apply penalty if needed.
                    drop_ratio = next_s1_prominence / (s2_prominence + 1e-9)
                    threshold = param(self.params, "forward_look_drop_threshold")
                    if drop_ratio < threshold:
                        severity = (threshold - drop_ratio) / threshold
                        forward_look_penalty = severity * param(self.params, "forward_look_max_penalty")
                        confidence = max(0.0, confidence - forward_look_penalty)
                        steps.append({
                            "step": "Forward-Look",
                            "detail": f"S2→S1 drop {drop_ratio:.2f}x < threshold {threshold:.1f}x → -{forward_look_penalty:.2f}",
                            "result": confidence,
                        })

        # --- Stability (pairing ratio) multiplier applied last ---
        # Scale confidence by recent pairing success so we don't over-penalize when S2 was absent at high BPM.
        if len(state.candidate_beats) >= 5:
            floor = param(self.params, "stability_confidence_floor")
            ceiling = param(self.params, "stability_confidence_ceiling")
            current_time_sec = s1_candidate_idx / self.sample_rate
            # During recovery, pairing_ratio can be low because S2 was physiologically absent at high BPM.
            # Use a higher floor so we don't penalize valid systole (S1→S2) pairs when S2 re-emerges.
            if (self.peak_bpm_time_sec is not None and
                self.recovery_end_time_sec is not None and
                self.peak_bpm_time_sec <= current_time_sec <= self.recovery_end_time_sec):
                recovery_floor = param(self.params, "recovery_phase_stability_floor")
                floor = max(floor, recovery_floor)
                steps.append({"step": "Recovery Phase", "detail": f"using floor {floor:.2f}", "result": confidence})
            stability_factor = np.interp(pairing_ratio, [0.0, 1.0], [floor, ceiling])
            confidence = max(0.0, min(1.0, confidence * stability_factor))
            steps.append({
                "step": "Stability",
                "detail": f"pairing ratio {pairing_ratio:.0%} → ×{stability_factor:.2f}",
                "result": confidence,
            })

        is_paired = confidence >= self.params['pairing_confidence_threshold']
        steps.append({
            "step": "Final",
            "detail": (
                f"score {confidence:.2f} vs threshold {self.params['pairing_confidence_threshold']:.2f} "
                f"→ {'Paired' if is_paired else 'Not Paired'}"
            ),
            "result": confidence,
        })
        return PairResult(bool(is_paired), float(confidence), steps, prominence_context)

    def prefer_second_candidate(self, state: AnalysisState, limits: Dict[str, float]) -> Optional[str]:
        """Prioritize skipping a weak peak. Both candidates still need the same pair test."""
        if not param(self.params, "enable_lookahead_skipping"):
            return None
        first, middle, second = state.all_peaks[state.loop_idx:state.loop_idx + 3]
        delay = (second - first) / self.sample_rate
        if not limits["s1_s2_min"] <= delay <= limits["s1_s2_max"]:
            return None
        s1, weak, s2 = map(state.prominence, (first, middle, second))
        threshold = param(self.params, "noise_prominence_threshold")
        if weak < s1 * threshold and weak < s2:
            return (
                f"Skipped weak middle peak (prominence {weak:.3f} < {threshold:.2f} × "
                f"S1 {s1:.3f} and below S2 {s2:.3f}). S1→S2 interval {delay:.3f}s "
                f"within [{limits['s1_s2_min']:.3f}, {limits['s1_s2_max']:.3f}]s."
            )
        return None
