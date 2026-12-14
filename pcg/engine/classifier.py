import numpy as np
import pandas as pd
from scipy.signal import find_peaks
import logging
from typing import NamedTuple, List, Dict, Tuple, Optional, Any
from .analysis_data_schema import AnalysisData

from .time_utils import dense_time_grid, rasterize_timeseries_linear, STANDARD_DT_SEC

from .confidence_engine import (
    AnalysisState,
    PairingEngine,
    PairResult,
    calculate_bpm_intervals,
    calculate_lone_s1_confidence,
    update_long_term_bpm,
    record_s1_outcome,
)
from .peak_utils import (
    PeakType,
    build_peak_prominence_detail_cache,
)
from .peak_label_scores import (
    label_scores_lone_s1_last_peak,
    label_scores_lone_s1_validated,
    label_scores_noise_middle_structural,
    label_scores_noise_rejected_lone,
    label_scores_paired_s1,
    label_scores_paired_s2,
)
from .config import param


class PeakCandidates(NamedTuple):
    """Read-only inputs shared by both classification passes on one envelope."""
    indices: np.ndarray
    prominence: Dict[int, Dict[str, Any]]


class PeakClassifier:
    """
    Encapsulates the logic for classifying raw audio peaks into S1, S2, and Noise.
    This class manages the state of the analysis loop, including BPM belief,
    beat candidates, and debug information.
    """
    def __init__(self, audio_envelope: np.ndarray, sample_rate: int, params: Dict,
                 start_bpm_hint: Optional[float], precomputed_noise_floor: pd.Series,
                 precomputed_troughs: np.ndarray, peak_bpm_time_sec: Optional[float],
                 recovery_end_time_sec: Optional[float],
                 pass1_bpm: Optional[Dict[str, np.ndarray]] = None,
                 candidates: Optional[PeakCandidates] = None):

        self.audio_envelope = audio_envelope
        self.sample_rate = sample_rate
        self.params = params
        self.pairing_engine = PairingEngine(
            sample_rate, params, peak_bpm_time_sec, recovery_end_time_sec,
        )

        if candidates is None:
            raw = self._find_raw_peaks(precomputed_noise_floor.values)
            peaks = self._refine_peaks_by_center_of_mass(raw)
            candidates = PeakCandidates(
                peaks, build_peak_prominence_detail_cache(peaks, audio_envelope, precomputed_troughs, sample_rate)
            )
        self.candidates = candidates
        # The pass 1 curve is chronological. Sample it once at each candidate,
        # holding its endpoint values outside the measured range.
        self.bpm_prior = None
        if pass1_bpm is not None and len(pass1_bpm["curve_times"]) >= 2:
            self.bpm_prior = np.interp(
                candidates.indices / sample_rate, pass1_bpm["curve_times"], pass1_bpm["curve_bpm"]
            )
        # Keep beat history, peak decisions and debug output private to this pass.
        self.state = AnalysisState(
            noise_floor_values=np.ascontiguousarray(precomputed_noise_floor.to_numpy(dtype=np.float64, copy=False)),
            all_peaks=candidates.indices,
            long_term_bpm=float(start_bpm_hint) if start_bpm_hint else 80.0,
            analysis_data={"dynamic_noise_floor_series": precomputed_noise_floor, "trough_indices": precomputed_troughs},
            peak_prominence_detail_cache=candidates.prominence,
        )

    def classify_peaks(self) -> Tuple[np.ndarray, np.ndarray, AnalysisData]:
        """Main classification loop to iterate through all raw peaks."""
        if len(self.state.all_peaks) < 2:
            return self.state.all_peaks, self.state.all_peaks, {"peak_classifications": {}}

        while self.state.loop_idx < len(self.state.all_peaks):
            current_peak_idx = self.state.all_peaks[self.state.loop_idx]
            if self.bpm_prior is not None:
                self.state.long_term_bpm = float(self.bpm_prior[self.state.loop_idx])

            is_last_peak = self.state.loop_idx >= len(self.state.all_peaks) - 1

            if is_last_peak:
                self._handle_last_peak(current_peak_idx)
            else:
                self._process_peak_pair(current_peak_idx)

            self._append_bpm_history()

        return self._finalize_results()

    def _handle_last_peak(self, peak_idx: int):
        """Classify the final peak in the sequence."""
        self.state.candidate_beats.append(peak_idx)
        self.state.peak_classifications[peak_idx] = {
            "peak_type": PeakType.LONE_S1_LAST.value,
            "sections": [],
            "label_scores": label_scores_lone_s1_last_peak(),
        }
        self.state.loop_idx += 1

    def _calculate_pairing_ratio(self) -> float:
        """Calculate recent rhythm stability ratio."""
        history_window = param(self.params, "stability_history_window")
        if len(self.state.candidate_beats) < history_window:
            return 0.5

        recent_beats = self.state.candidate_beats[-history_window:]
        return sum(idx in self.state.paired_s2 for idx in recent_beats) / history_window

    def _process_peak_pair(self, s1: int) -> None:
        """Try each possible S2 once, preferring the nearer peak unless it looks weak."""
        state = self.state
        intervals = calculate_bpm_intervals(state.long_term_bpm, self.params)
        following = state.all_peaks[state.loop_idx + 1:state.loop_idx + 3]
        reason = self.pairing_engine.prefer_second_candidate(state, intervals) if len(following) == 2 else None
        order = (1, 0) if reason else range(len(following))
        ratio = self._calculate_pairing_ratio()
        for offset in order:
            s2 = following[offset]
            result = self.pairing_engine.attempt_pair(state, s1, s2, ratio, intervals)
            if not offset:
                # A lone S1's diagnostic always explains rejection of its immediate neighbor.
                adjacent = result
            if result.accepted:
                sections = []
                if offset:
                    kind = "lookahead" if reason else "skip_one"
                    sections.append({"type": kind, "text": reason or
                                     "Paired S1 with peak after next (middle labeled as noise)."})
                    state.peak_classifications[following[0]] = {
                        "peak_type": PeakType.NOISE.value,
                        "sections": [{"type": kind, "text": reason or "Skipped as noise (S2 was next peak)."}],
                        "label_scores": label_scores_noise_middle_structural(),
                    }
                sections.extend([
                    {"type": "confidence_trace", "steps": result.steps},
                    {"type": "prominence", "details": result.prominence},
                ])
                self._accept_pair(s1, s2, sections, result.confidence)
                state.loop_idx += 2 + offset
                return

        record_s1_outcome(state, s1 / self.sample_rate, False, self.params)
        self._classify_lone_peak(s1, adjacent, intervals["rr_interval"])
        state.loop_idx += 1

    def _accept_pair(self, s1: int, s2: int, sections: List[Dict[str, Any]], confidence: float) -> None:
        state = self.state
        state.accept_pair(s1, s2, self.sample_rate, self.params)
        record_s1_outcome(state, s1 / self.sample_rate, True, self.params)
        state.peak_classifications[s1] = {
            "peak_type": PeakType.S1_PAIRED.value,
            "sections": sections,
            "label_scores": label_scores_paired_s1(confidence),
        }
        state.peak_classifications[s2] = {
            "peak_type": PeakType.S2_PAIRED.value,
            "sections": sections,
            "label_scores": label_scores_paired_s2(confidence),
        }

    def _append_bpm_history(self):
        """When no pass 1 prior: update long_term_bpm from last R-R (pass 1 run). Then append (time, bpm) for plotting."""
        if self.bpm_prior is None and len(self.state.candidate_beats) > 1:
            new_rr = (self.state.candidate_beats[-1] - self.state.candidate_beats[-2]) / self.sample_rate
            if new_rr > 0:
                self.state.long_term_bpm = update_long_term_bpm(
                    new_rr, self.state.long_term_bpm, self.params
                )
        if self.state.candidate_beats:
            time_sec = self.state.candidate_beats[-1] / self.sample_rate
            self.state.long_term_bpm_history.append((time_sec, self.state.long_term_bpm))

    def _finalize_results(self) -> Tuple[np.ndarray, np.ndarray, Dict]:
        """Finalizes and returns the analysis results."""
        final_peaks = np.asarray(self.state.candidate_beats, dtype=np.intp)
        self.state.analysis_data["peak_classifications"] = self.state.peak_classifications
        self.state.analysis_data["s1_s2_pairs"] = list(self.state.paired_s2.items())
        if self.state.long_term_bpm_history:
            lt_bpm_times, lt_bpm_values = zip(*self.state.long_term_bpm_history)
            # Canonical Pass 2 belief BPM representation: dense raster (dt=0.05s).
            t = np.asarray(lt_bpm_times, dtype=np.float64)
            y = np.asarray(lt_bpm_values, dtype=np.float64)
            dur = float(final_peaks[-1] / self.sample_rate) if len(final_peaks) else (float(np.max(t)) if len(t) else 0.0)
            t_grid = dense_time_grid(dur, STANDARD_DT_SEC)
            fb = float(y[0]) if len(y) and np.isfinite(y[0]) and y[0] > 0 else 80.0
            bpm_grid = rasterize_timeseries_linear(t, y, t_grid, fallback=fb)
            self.state.analysis_data["pass2_lt_bpm_times"] = t_grid
            self.state.analysis_data["pass2_lt_bpm"] = bpm_grid
        return final_peaks, self.state.all_peaks, self.state.analysis_data

    def _find_raw_peaks(self, height_threshold: np.ndarray) -> np.ndarray:
        """Finds all potential peaks above the given height threshold."""
        prominence_thresh = np.quantile(self.audio_envelope, self.params['peak_prominence_quantile'])
        min_peak_dist_samples = int(self.params['min_peak_distance_sec'] * self.sample_rate)
        peaks, _ = find_peaks(self.audio_envelope, height=height_threshold, prominence=prominence_thresh, distance=min_peak_dist_samples)
        logging.info("Found %d raw peaks using dynamic height threshold.", len(peaks))
        return peaks

    def _refine_peaks_by_center_of_mass(self, peaks: np.ndarray) -> np.ndarray:
        """
        Refines each peak to the super-Gaussian-weighted center-of-mass of the envelope
        in a window around it. If two refined positions are within 50 ms, keeps the one
        with higher weighted mass (drops the smaller / noisier one).
        """
        if len(peaks) == 0:
            return peaks
        envelope = self.audio_envelope
        n_samples = len(envelope)
        window_ms = float(param(self.params, "peak_refine_window_ms"))
        max_shift_ms = float(param(self.params, "peak_refine_max_shift_ms"))
        n_exp = float(param(self.params, "peak_refine_super_gaussian_n"))
        window_samples = int(window_ms * self.sample_rate / 1000)
        half = max(1, window_samples // 2)
        max_shift_samples = max(0, int(max_shift_ms * self.sample_rate / 1000))
        # Sigma so that flat top spans center; standard choice ~ window/4
        sigma = max(1.0, window_samples / 4.0)
        min_dist_samples = max(1, int(0.05 * self.sample_rate))  # 50 ms

        refined_with_mass: List[Tuple[int, float]] = []
        for peak_idx in peaks:
            left = max(0, peak_idx - half)
            right = min(n_samples - 1, peak_idx + half)
            t = np.arange(left, right + 1, dtype=np.float64)
            dist = np.abs(t - peak_idx)
            weights = np.exp(-((dist / sigma) ** n_exp))
            weighted_env = weights * envelope[left : right + 1]
            mass = float(np.sum(weighted_env))
            if mass <= 0:
                refined_idx = int(peak_idx)
            else:
                com = float(np.sum(t * weighted_env) / mass)
                com_clipped = np.clip(
                    com,
                    peak_idx - max_shift_samples,
                    peak_idx + max_shift_samples,
                )
                refined_idx = int(round(com_clipped))
                refined_idx = max(0, min(n_samples - 1, refined_idx))
            refined_with_mass.append((refined_idx, mass))

        refined_with_mass.sort(key=lambda x: x[0])
        result: List[Tuple[int, float]] = []
        for index, mass in refined_with_mass:
            if not result or index - result[-1][0] >= min_dist_samples:
                result.append((index, mass))
            elif mass > result[-1][1]:
                result[-1] = (index, mass)

        out = np.array([index for index, _ in result], dtype=peaks.dtype)
        if len(out) < len(peaks):
            logging.info(
                "Peak refinement: %d -> %d peaks after CoM shift and 50 ms merge.",
                len(peaks),
                len(out),
            )
        return out

    def _classify_lone_peak(self, peak_idx: int, failed_pair: PairResult, expected_rr: float):
        """Validates if an unpaired peak is a Lone S1 or Noise."""
        is_valid, lone_s1_lines, lone_conf = self._validate_lone_s1(peak_idx, expected_rr)
        sections: List[Dict[str, Any]] = [
            {"type": "confidence_trace", "steps": failed_pair.steps},
            {"type": "lone_s1", "lines": lone_s1_lines, "validated": is_valid},
        ]
        self.state.consecutive_noise = 0 if is_valid else self.state.consecutive_noise + 1
        if is_valid:
            self.state.candidate_beats.append(peak_idx)
            self.state.peak_classifications[peak_idx] = {
                "peak_type": PeakType.LONE_S1_VALIDATED.value,
                "sections": sections,
                "label_scores": label_scores_lone_s1_validated(lone_conf),
            }
        else:
            self.state.peak_classifications[peak_idx] = {
                "peak_type": PeakType.NOISE.value,
                "sections": sections,
                "label_scores": label_scores_noise_rejected_lone(lone_conf, failed_pair.confidence),
            }

    def _validate_lone_s1(self, current_peak_idx: int, expected_rr: float) -> Tuple[bool, List[str], float]:
        """Performs checks to determine if a peak is a valid Lone S1. Returns (is_valid, detail_lines, final_score)."""
        pos = self.state.loop_idx
        peaks = self.state.all_peaks
        if not self.state.candidate_beats:
            return True, ["Outcome: First beat (no prior rhythm to compare) → Validated Lone S1 → --"], 1.0

        confidence, detail_lines = calculate_lone_s1_confidence(
            current_peak_idx,
            self.state.candidate_beats[-1],
            expected_rr,
            self.audio_envelope,
            self.state.noise_floor_values,
            self.sample_rate,
            self.params,
            consecutive_noise=self.state.consecutive_noise,
            next_next_peak_idx=int(peaks[pos + 2]) if pos + 2 < len(peaks) else None,
        )

        penalty = self.state.prominence_penalty(current_peak_idx, self.params, paired=False)
        if penalty is not None:
            factor, detail = penalty
            confidence *= factor
            detail_lines.append(f"Absolute Prominence: {detail} → {confidence:.2f}")

        # The last peak is handled separately, so a neighbor always exists here.
        neighbor = peaks[pos + 1]
        forward = (neighbor - current_peak_idx) / self.sample_rate
        if forward < expected_rr * 0.45:
            minimum = float(param(self.params, "lone_s1_forward_s1_vs_s2_min_ratio"))
            if self.audio_envelope[current_peak_idx] < self.audio_envelope[neighbor] * minimum:
                detail_lines.append(
                    f"Forward check: next peak too close ({forward:.3f}s) and not strong enough → veto → 0.00"
                )
                confidence = 0.0

        # --- 4. Final threshold check ---
        threshold = param(self.params, "lone_s1_confidence_threshold")
        if confidence < threshold:
            detail_lines.append(
                f"Outcome: score {confidence:.2f} < threshold {threshold:.2f} → Rejected Lone S1 → {confidence:.2f}"
            )
            return False, detail_lines, float(confidence)
        detail_lines.append(
            f"Outcome: score {confidence:.2f} >= threshold {threshold:.2f} → Validated Lone S1 → {confidence:.2f}"
        )
        return True, detail_lines, float(confidence)
