"""Huo et al. (2026) online heart sound segmentation reference implementation.

Self-contained Python reference implementation of:
    Y. Huo, X. Zhang, Y. Ni, F. Zhao, and X. Yan,
    "Online heart sound segmentation as temporal tracking: a closed-loop
    prediction-detection-update framework,"
    Biomed. Phys. Eng. Express 12 (2026) 055038.
"""

from .config import FS_HZ, HuoConfig, preset_configs
from .correlation_filter import AdaptiveCorrelationFilter
from .kalman import H_MAT, TemporalKalmanFilter
from .mks import mks_intersections, mks_progressive, mks_sequences, refine_boundary
from .signal import extract_seed_states, preprocess_pcg
from .tracker import TrackedEvent, segment_recording, track_sound

__all__ = [
    "FS_HZ",
    "H_MAT",
    "HuoConfig",
    "AdaptiveCorrelationFilter",
    "TemporalKalmanFilter",
    "TrackedEvent",
    "extract_seed_states",
    "mks_intersections",
    "mks_progressive",
    "mks_sequences",
    "preprocess_pcg",
    "preset_configs",
    "refine_boundary",
    "segment_recording",
    "track_sound",
]
