"""Time grids and duration estimates shared by Pass 3 repair and gap plots."""

from typing import Optional

import numpy as np

from .time_utils import dense_time_grid, rasterize_timeseries_linear


def dense_raster(times, values, n_samples, sample_rate, *, fallback_bpm=None):
    """Sample every 50 ms. Only the BPM prior has a fallback for missing data."""
    if sample_rate <= 0 or n_samples <= 0:
        return np.empty(0), np.empty(0)
    if fallback_bpm is None and (len(times) < 2 or len(times) != len(values)):
        return np.empty(0), np.empty(0)
    grid = dense_time_grid(n_samples / float(sample_rate))
    result = rasterize_timeseries_linear(times, values, grid, fallback=fallback_bpm)
    if fallback_bpm is not None:
        result[result <= 0] = fallback_bpm
    return grid, result


def _interp_piecewise_linear(
    t_query: float,
    t: np.ndarray,
    y: np.ndarray,
) -> Optional[float]:
    """1D linear interpolation with constant edge extrapolation; returns None if empty."""
    if t is None or y is None or len(t) < 2 or len(t) != len(y):
        return None
    tq = float(t_query)
    val = float(np.interp(tq, t, y, left=float(y[0]), right=float(y[-1])))
    if not np.isfinite(val):
        return None
    return val


def phase_durations(t_mid, bpm, ivs, systole_t, systole_dur, diastole_t, diastole_dur):
    """Use measured phases where available and nominal intervals elsewhere."""
    systole = _interp_piecewise_linear(t_mid, systole_t, systole_dur)
    if systole is None:
        systole = float(ivs.get("s1_s2_nominal", 0.300))
    diastole = _interp_piecewise_linear(t_mid, diastole_t, diastole_dur)
    if diastole is None:
        rr = 60.0 / bpm if bpm > 0 else 0.75
        diastole = float(ivs.get("s2_s1_nominal", max(0.0, rr - systole)))
    return float(ivs.get("s1_nominal", 0.040)), systole, float(ivs.get("s2_nominal", 0.030)), diastole
