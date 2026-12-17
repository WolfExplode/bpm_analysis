"""Closed-loop prediction-detection-update PCG tracker (Huo et al., 2026)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .config import FS_HZ, HuoConfig
from .correlation_filter import AdaptiveCorrelationFilter
from .kalman import TemporalKalmanFilter
from .mks import refine_boundary
from .signal import extract_seed_states, preprocess_pcg


@dataclass(frozen=True)
class TrackedEvent:
    """One segmented S1 or S2 event output by the tracker (times in seconds)."""

    onset_sec: float
    offset_sec: float
    ref_sec: float
    confidence: float
    used_extended_search: bool


def track_sound(
    signal_2k: np.ndarray,
    seed_spans_sec: Sequence[Tuple[float, float]],
    cfg: HuoConfig = HuoConfig(),
) -> List[TrackedEvent]:
    """Track all subsequent occurrences of one heart sound class (S1 or S2) after its 2 seeds.

    Args:
        signal_2k: 1D 2 kHz preprocessed PCG waveform.
        seed_spans_sec: First two ground-truth (onset_sec, offset_sec) spans of this sound.
        cfg: Tracker hyperparameters (defaults to Table 2 of Huo et al. 2026).

    Returns:
        Tracked events after the two initialization seeds, in chronological order.
    """
    sig = np.asarray(signal_2k, dtype=float)
    seed_states, _ = extract_seed_states(
        sig, seed_spans_sec, consistent_polarity=cfg.consistent_polarity
    )

    corr_filter = AdaptiveCorrelationFilter(sig, seed_states[:, 0], cfg)
    kf = TemporalKalmanFilter(seed_states, cfg)

    events: List[TrackedEvent] = []
    n = len(sig)
    bnd_radius = cfg.boundary_samples if cfg.use_mks else 0

    while True:
        # (1) State prediction (Eqs. 14-15)
        prior, p_prior = kf.predict()
        if round(prior[0]) >= n:
            break

        # (2) Reference-point localization with confidence-guided recovery (Eqs. 29-31)
        ref, conf, extended = corr_filter.search(sig, prior[0])

        # (3) Boundary detection via MKS change-point test (Eqs. 1-2, 32-36)
        nom_onset = ref - prior[1]
        nom_offset = ref + prior[2]
        onset = refine_boundary(sig, nom_onset, bnd_radius)
        offset = refine_boundary(sig, nom_offset, bnd_radius)
        onset = float(np.clip(onset, 0.0, max(0.0, ref - 2.0)))
        offset = float(np.clip(offset, min(float(n - 1), ref + 2.0), float(n - 1)))

        # (4) Model updating: Kalman state + adaptive correlation filter
        measurement = np.array([ref, onset, offset], dtype=float)
        post = kf.update(prior, p_prior, measurement)

        if conf >= cfg.min_update_conf:
            corr_filter.update(sig, ref)

        # Report onset/offset measurements (or posterior extents when MKS is disabled)
        out_onset = onset if cfg.use_mks else float(np.clip(post[0] - post[1], 0.0, n - 1))
        out_offset = offset if cfg.use_mks else float(np.clip(post[0] + post[2], 0.0, n - 1))

        events.append(
            TrackedEvent(
                onset_sec=out_onset / FS_HZ,
                offset_sec=out_offset / FS_HZ,
                ref_sec=ref / FS_HZ,
                confidence=conf,
                used_extended_search=extended,
            )
        )

    return events


def segment_recording(
    audio: np.ndarray,
    sample_rate: int,
    s1_seeds_sec: Sequence[Tuple[float, float]],
    s2_seeds_sec: Sequence[Tuple[float, float]],
    cfg: HuoConfig = HuoConfig(),
) -> Dict[str, List[TrackedEvent]]:
    """Run independent S1 and S2 online trackers on a PCG recording (Section 2)."""
    sig = preprocess_pcg(audio, sample_rate)
    results: Dict[str, List[TrackedEvent]] = {}
    if len(s1_seeds_sec) == 2:
        results["S1"] = track_sound(sig, s1_seeds_sec, cfg)
    else:
        results["S1"] = []
    if len(s2_seeds_sec) == 2:
        results["S2"] = track_sound(sig, s2_seeds_sec, cfg)
    else:
        results["S2"] = []
    return results
