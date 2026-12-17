"""State-space Kalman filter with moving-average adaptive Q/R (Sections 2.1-2.2 & 3.4)."""

from __future__ import annotations

from collections import deque
from typing import Deque, Tuple

import numpy as np

from .config import FS_HZ, HuoConfig

# Measurement matrix H mapping [t_ref, w_l, w_r]^T -> [t_de, t_onset, t_offset]^T (Eq. 12)
H_MAT = np.array(
    [
        [1.0, 0.0, 0.0],
        [1.0, -1.0, 0.0],
        [1.0, 0.0, 1.0],
    ],
    dtype=float,
)
I3 = np.eye(3, dtype=float)


class TemporalKalmanFilter:
    """1D temporal target tracker for a single heart sound class (S1 or S2).

    State vector (Eq. 10): X_k = [t_ref(k), w_l(k), w_r(k)]^T (samples at 2 kHz).
    Measurement vector (Eq. 12): Z_k = [t_de(k), t_onset(k), t_offset(k)]^T.
    """

    def __init__(self, seed_states: np.ndarray, cfg: HuoConfig) -> None:
        self.cfg = cfg
        first, second = seed_states[0], seed_states[1]
        self.state = second.astype(float, copy=True)
        self.prev_ref = float(second[0])

        raw_period = float(second[0] - first[0])
        self.initial_period = float(
            np.clip(raw_period, cfg.min_period_sec * FS_HZ, cfg.max_period_sec * FS_HZ)
        )
        self.rr_history: Deque[float] = deque([self.initial_period], maxlen=max(5, cfg.cov_window_nmax))
        self.ema_period = self.initial_period

        # Record-specific initial Q_0, R_0, P_0 (Eqs. 44-49, with consistent dimensions & floors)
        pred_second = np.array([first[0] + self.initial_period, first[1], first[2]], dtype=float)
        state_diff = second - pred_second
        meas_diff = H_MAT @ state_diff

        q_floors = np.array([cfg.q_ref_floor, cfg.q_ext_floor, cfg.q_ext_floor], dtype=float)
        r_floors = np.array([cfg.r_ref_floor, cfg.r_ext_floor, cfg.r_ext_floor], dtype=float)

        self.q = np.diag(np.maximum(state_diff**2, q_floors))
        self.r = np.diag(np.maximum(meas_diff**2, r_floors))
        self.p = np.diag(np.maximum(state_diff**2, q_floors))
        self._recent_covs: Deque[Tuple[np.ndarray, np.ndarray]] = deque(maxlen=max(1, cfg.cov_window_nmax))

    def current_period(self) -> float:
        mode = self.cfg.period_mode
        if mode == "fixed":
            return self.initial_period
        if mode == "last":
            return self.rr_history[-1]
        if mode == "ema":
            return self.ema_period
        # Default "med5": median of recent Nmax intervals resists single-beat jitter
        return float(np.median(list(self.rr_history)[-self.cfg.cov_window_nmax :]))

    def predict(self) -> Tuple[np.ndarray, np.ndarray]:
        """Prediction step (Eqs. 14-15): X'_{k+1} = F X_k + u_k, P'_{k+1} = F P_k F^T + Q_k."""
        prior = self.state.copy()
        prior[0] += self.current_period()
        p_prior = self.p + self.q
        return prior, p_prior

    def update(self, prior: np.ndarray, p_prior: np.ndarray, measurement: np.ndarray) -> np.ndarray:
        """Measurement update (Eqs. 16-18, Joseph form) + moving-average adaptive Q/R."""
        cfg = self.cfg
        if not cfg.use_kalman:
            # Table 7 w/o Kalman ablation: keep fixed initial extents, extrapolate from detected ref
            post = np.array([measurement[0], self.state[1], self.state[2]], dtype=float)
            self.prev_ref = float(post[0])
            self.state = post
            return post

        innov_cov = H_MAT @ p_prior @ H_MAT.T + self.r
        gain = np.linalg.solve(innov_cov, H_MAT @ p_prior).T
        post = prior + gain @ (measurement - H_MAT @ prior)
        post[1:] = np.clip(post[1:], 10.0, 0.25 * FS_HZ)

        # Joseph stabilized covariance update
        residual = I3 - gain @ H_MAT
        self.p = residual @ p_prior @ residual.T + gain @ self.r @ gain.T

        # Update period history from posterior reference progression
        new_rr = float(
            np.clip(post[0] - self.prev_ref, cfg.min_period_sec * FS_HZ, cfg.max_period_sec * FS_HZ)
        )
        self.rr_history.append(new_rr)
        self.ema_period = 0.7 * self.ema_period + 0.3 * new_rr
        self.prev_ref = float(post[0])
        self.state = post

        # Moving-average adaptive Q and R update (Section 3.4, Table 2: Nmax, alpha)
        alpha = cfg.forgetting_alpha
        if alpha > 0.0:
            q_sample = (post - prior) ** 2
            r_sample = (measurement - H_MAT @ post) ** 2
            self._recent_covs.append((q_sample, r_sample))
            q_mean = np.mean([item[0] for item in self._recent_covs], axis=0)
            r_mean = np.mean([item[1] for item in self._recent_covs], axis=0)
            q_min = np.array([16.0, 4.0, 4.0], dtype=float)
            r_min = np.array([4.0, 4.0, 4.0], dtype=float)
            self.q = (1.0 - alpha) * self.q + alpha * np.diag(np.maximum(q_mean, q_min))
            self.r = (1.0 - alpha) * self.r + alpha * np.diag(np.maximum(r_mean, r_min))

        return post
