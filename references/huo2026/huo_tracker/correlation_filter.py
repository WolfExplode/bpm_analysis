"""Adaptive 1D frequency-domain correlation filter (Section 2.3.1, Eqs. 22-31)."""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.fft import irfft, next_fast_len, rfft

from .config import FS_HZ, HuoConfig


class AdaptiveCorrelationFilter:
    """1D MOSSE-style adaptive correlation filter with confidence-guided search.

    Equations (22)-(28) train and recursively update H_bar = A / B in the frequency domain
    against a 1D Gaussian ideal output g centered on the target reference point.
    Equations (30)-(31) score each shifted candidate segment by the normalized correlation
    between its predicted response and the ideal Gaussian response.
    """

    def __init__(self, signal: np.ndarray, seed_refs: Sequence[float], cfg: HuoConfig) -> None:
        self.cfg = cfg
        self.half = cfg.template_half_samples
        self.length = 2 * self.half + 1
        self.nfft = next_fast_len(self.length, real=True)

        t_ms = np.arange(-self.half, self.half + 1, dtype=float) / FS_HZ * 1000.0
        self.goal = np.exp(-0.5 * (t_ms / cfg.gaussian_sigma_ms) ** 2)
        self.goal_centered = self.goal - float(np.mean(self.goal))
        self.goal_norm = float(
            np.linalg.norm(self.goal_centered if cfg.similarity == "pearson" else self.goal)
        )
        self.target_fft = rfft(self.goal, n=self.nfft)
        self.window = np.hanning(self.length) if cfg.use_hann_window else np.ones(self.length)

        # Initialize numerator A and denominator B from seed events (Eq. 25)
        n_bins = len(self.target_fft)
        self.a = np.zeros(n_bins, dtype=np.complex128)
        self.b = np.zeros(n_bins, dtype=float) if cfg.filter_mode == "per_bin" else 0.0
        self.ref_rms = 0.0

        for ref in seed_refs:
            seg = self._extract_segment(signal, round(ref))
            self.ref_rms += float(np.sqrt(np.mean(seg**2)))
            spec = rfft(seg, n=self.nfft)
            self.a += spec.conj() * self.target_fft
            if cfg.filter_mode == "per_bin":
                self.b += spec.real**2 + spec.imag**2
            else:
                self.b += float(self.nfft * np.dot(seg, seg))

        count = max(1, len(seed_refs))
        self.a /= count
        self.b /= count
        self.ref_rms /= count
        self.kernel = self._compute_kernel()

    def _compute_kernel(self) -> np.ndarray:
        if self.cfg.filter_mode == "per_bin":
            return self.a / (self.b + self.cfg.filter_reg + 1e-12)
        denom = max(float(self.b) + self.cfg.filter_reg, 1e-12)
        return self.a / denom

    def _extract_segment(self, signal: np.ndarray, center: int) -> np.ndarray:
        lo = center - self.half
        hi = center + self.half + 1
        if lo >= 0 and hi <= len(signal):
            seg = signal[lo:hi].astype(float, copy=True)
        else:
            seg = np.zeros(self.length, dtype=float)
            src_lo = max(0, lo)
            src_hi = min(len(signal), hi)
            if src_hi > src_lo:
                seg[src_lo - lo : src_hi - lo] = signal[src_lo:src_hi]
        if self.cfg.use_hann_window:
            seg = (seg - float(np.mean(seg))) * self.window
        return seg

    def _score_range(self, signal: np.ndarray, lo: int, hi: int) -> Tuple[np.ndarray, np.ndarray]:
        """Evaluate correlation scores and segment RMS across candidate centers [lo, hi] inclusive."""
        if hi < lo:
            return np.empty(0, dtype=float), np.empty(0, dtype=float)
        src_lo = lo - self.half
        src_hi = hi + self.half + 1
        pad_l = max(0, -src_lo)
        pad_r = max(0, src_hi - len(signal))
        block = signal[max(0, src_lo) : min(len(signal), src_hi)]
        if pad_l or pad_r:
            block = np.pad(block, (pad_l, pad_r))
        windows = sliding_window_view(block, self.length)
        if self.cfg.use_hann_window:
            windows = (windows - windows.mean(axis=1, keepdims=True)) * self.window
        rms = np.sqrt(np.mean(windows**2, axis=1))
        responses = irfft(rfft(windows, n=self.nfft, axis=1) * self.kernel, n=self.nfft, axis=1)[
            :, : self.length
        ]
        if self.cfg.similarity == "pearson":
            resp_c = responses - responses.mean(axis=1, keepdims=True)
            norms = np.linalg.norm(resp_c, axis=1)
            scores = (resp_c @ self.goal_centered) / np.maximum(norms * self.goal_norm, 1e-12)
        else:
            norms = np.linalg.norm(responses, axis=1)
            scores = (responses @ self.goal) / np.maximum(norms * self.goal_norm, 1e-12)
        return scores, rms

    def _rank_scores(self, scores: np.ndarray, rms: np.ndarray) -> np.ndarray:
        """Apply optional steelman amplitude weighting; unchanged when energy_weight == 0."""
        w = self.cfg.energy_weight
        if w <= 0.0 or self.ref_rms <= 0.0:
            return scores
        amp_ratio = np.minimum(rms / self.ref_rms, 1.5) / 1.5
        return (1.0 - w) * scores + w * amp_ratio

    def search(self, signal: np.ndarray, predicted_ref: float) -> Tuple[float, float, bool]:
        """Localize reference point using local-first, confidence-guided extended search.

        Returns:
            (detected_ref_sample, confidence_score, used_extended_search)
        """
        center = round(predicted_ref)
        n = len(signal)
        local_r = self.cfg.local_samples
        ext_r = self.cfg.extension_samples

        loc_lo = max(0, center - local_r)
        loc_hi = min(n - 1, center + local_r)
        loc_scores, loc_rms = self._score_range(signal, loc_lo, loc_hi)
        if len(loc_scores) == 0:
            return float(np.clip(center, 0, n - 1)), 0.0, False

        loc_ranked = self._rank_scores(loc_scores, loc_rms)
        best_loc = int(np.argmax(loc_ranked))
        best_loc_conf = float(loc_scores[best_loc])

        if best_loc_conf >= self.cfg.confidence_tau or ext_r <= 0:
            return float(self._localize(signal, loc_lo + best_loc)), best_loc_conf, False

        # Confidence below tau: expand into extended search regions on both sides (Section 2(2)-(3))
        full_lo = max(0, center - (local_r + ext_r))
        full_hi = min(n - 1, center + (local_r + ext_r))
        best_pos = loc_lo + best_loc
        best_rank = float(loc_ranked[best_loc])
        best_conf = best_loc_conf

        for side_lo, side_hi in ((full_lo, loc_lo - 1), (loc_hi + 1, full_hi)):
            if side_hi < side_lo:
                continue
            s_scores, s_rms = self._score_range(signal, side_lo, side_hi)
            s_ranked = self._rank_scores(s_scores, s_rms)
            idx = int(np.argmax(s_ranked))
            if float(s_ranked[idx]) > best_rank:
                best_rank = float(s_ranked[idx])
                best_conf = float(s_scores[idx])
                best_pos = side_lo + idx

        return float(self._localize(signal, best_pos)), best_conf, True

    def _localize(self, signal: np.ndarray, pos: int) -> int:
        """Optionally shift the chosen candidate by its response-peak displacement (standard MOSSE)."""
        if self.cfg.localize != "response_peak":
            return pos
        seg = self._extract_segment(signal, pos)
        resp = irfft(rfft(seg, n=self.nfft) * self.kernel, n=self.nfft)[: self.length]
        limit = round(self.cfg.peak_shift_max_ms * FS_HZ / 1000.0)
        lo, hi = self.half - limit, self.half + limit + 1
        shift = int(np.argmax(resp[lo:hi])) + lo - self.half
        return int(np.clip(pos + shift, 0, len(signal) - 1))

    def update(self, signal: np.ndarray, ref_sample: float) -> None:
        """Online recursive filter update (Eqs. 26-28)."""
        eta = self.cfg.learning_rate_eta
        if eta <= 0.0:
            return
        seg = self._extract_segment(signal, round(ref_sample))
        spec = rfft(seg, n=self.nfft)
        self.a = (1.0 - eta) * self.a + eta * (spec.conj() * self.target_fft)
        if self.cfg.filter_mode == "per_bin":
            self.b = (1.0 - eta) * self.b + eta * (spec.real**2 + spec.imag**2)
        else:
            self.b = (1.0 - eta) * float(self.b) + eta * float(self.nfft * np.dot(seg, seg))
        self.ref_rms = (1.0 - eta) * self.ref_rms + eta * float(np.sqrt(np.mean(seg**2)))
        self.kernel = self._compute_kernel()
