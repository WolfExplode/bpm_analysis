"""Mann-Kendall-Sneyers (MKS) change-point boundary detector (Section 2.3.2, Eqs. 32-36)."""

from __future__ import annotations

from functools import lru_cache
from typing import List, Tuple

import numpy as np

Z_95: float = 1.96


@lru_cache(maxsize=128)
def _mks_moments(length: int) -> Tuple[np.ndarray, np.ndarray]:
    """Theoretical mean mu(n) and std sigma(n) of rank sum S(n) under i.i.d. null (Eqs. 34-35)."""
    n = np.arange(1, length + 1, dtype=float)
    mu = n * (n - 1.0) / 4.0
    std = np.sqrt(n * (n - 1.0) * (2.0 * n + 5.0) / 72.0)
    std[0] = 1.0
    return mu, std


def mks_progressive(x: np.ndarray) -> np.ndarray:
    """Compute progressive Mann-Kendall statistic UF(n) for n = 1..N (Eqs. 32-36)."""
    arr = np.asarray(x, dtype=float)
    n = len(arr)
    if n == 0:
        return np.empty(0, dtype=float)
    if n == 1:
        return np.zeros(1, dtype=float)
    mu, std = _mks_moments(n)
    # Vectorized pairwise indicator I(x_i > x_j) for 1 <= j < i <= n
    wins = np.tril(arr[:, None] > arr[None, :], -1).sum(axis=1)
    uf = (np.cumsum(wins, dtype=float) - mu) / std
    uf[0] = 0.0
    return uf


def mks_sequences(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return both progressive UF(n) and retrograde UB(n) sequences (Section 2.3.2)."""
    uf = mks_progressive(x)
    ub = -mks_progressive(x[::-1])[::-1]
    return uf, ub


def mks_intersections(x: np.ndarray, *, z_limit: float = Z_95) -> List[float]:
    """Return sub-sample indices where UF(n) and UB(n) intersect within +/- z_limit."""
    arr = np.asarray(x, dtype=float)
    if len(arr) < 3 or float(np.ptp(arr)) == 0.0:
        return []
    uf, ub = mks_sequences(arr)
    diff = uf - ub
    hits: List[float] = []
    for idx in np.flatnonzero(diff == 0.0):
        if abs(float(uf[idx])) <= z_limit:
            hits.append(float(idx))
    for idx in np.flatnonzero(diff[:-1] * diff[1:] < 0.0):
        frac = float(diff[idx] / (diff[idx] - diff[idx + 1]))
        z_cross = float(uf[idx] + frac * (uf[idx + 1] - uf[idx]))
        if abs(z_cross) <= z_limit:
            hits.append(float(idx) + frac)
    hits.sort()
    return hits


def refine_boundary(signal: np.ndarray, nominal_sample: float, half_width_samples: int) -> float:
    """Refine a nominal onset/offset using MKS within +/- half_width_samples.

    Matches Section 2.3.2 (p. 10-11): valid intersections inside the 95% CI (|Z| <= 1.96)
    are averaged; if no valid intersection exists, returns `nominal_sample`.
    """
    if half_width_samples <= 0:
        return float(nominal_sample)
    center = round(nominal_sample)
    start = max(0, center - half_width_samples)
    stop = min(len(signal), center + half_width_samples + 1)
    hits = mks_intersections(signal[start:stop])
    if not hits:
        return float(nominal_sample)
    return float(start + sum(hits) / len(hits))
