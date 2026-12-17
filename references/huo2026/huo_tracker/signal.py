"""Audio preprocessing and two-event seed initialization for Huo et al. (2026)."""

from __future__ import annotations

from math import gcd
from typing import Sequence, Tuple

import numpy as np
from scipy.signal import resample_poly

from .config import FS_HZ


def preprocess_pcg(audio: np.ndarray, sample_rate: int, *, normalize: bool = True) -> np.ndarray:
    """Resample PCG audio to 2 kHz using an anti-aliasing polyphase filter (Section 3.4).

    Figures 2, 4, 5, 6, and 7 in Huo et al. (2026) operate on z-score normalized
    2 kHz waveforms ("Normalized Amplitude").
    """
    sig = np.asarray(audio, dtype=float)
    if sig.ndim == 2:
        sig = sig.mean(axis=1)
    if sig.ndim != 1 or len(sig) == 0 or not np.isfinite(sig).all() or sample_rate <= 0:
        raise ValueError("Expected finite mono/stereo audio and a positive sample rate")
    if sample_rate != FS_HZ:
        div = gcd(int(sample_rate), FS_HZ)
        sig = resample_poly(sig, FS_HZ // div, int(sample_rate) // div)
    if normalize:
        std = float(np.std(sig))
        if std > 0.0:
            sig = (sig - float(np.mean(sig))) / std
        else:
            sig = sig - float(np.mean(sig))
    return sig


def extract_seed_states(
    signal: np.ndarray,
    seed_spans_sec: Sequence[Tuple[float, float]],
    *,
    consistent_polarity: bool = True,
) -> Tuple[np.ndarray, str]:
    """Build initial [t_ref, w_l, w_r] state vectors (in samples) from the first two ground-truth events.

    Section 2.1 and Figure 5 anchor S1 or S2 on a characteristic waveform extremum
    (valley for S1 in a0001, peak for S2 in a0001). When `consistent_polarity=True`,
    both seeds use the same extremum sign chosen by total positive vs negative peak
    magnitude across the two seeds, preventing half-cycle misalignment.
    """
    if len(seed_spans_sec) != 2:
        raise ValueError("Huo et al. (2026) initialization requires exactly 2 seed spans")

    n = len(signal)
    bounds = []
    last_end = 0
    for onset_s, offset_s in seed_spans_sec:
        a = max(0, round(onset_s * FS_HZ))
        b = min(n, round(offset_s * FS_HZ))
        if not (0 <= a < b <= n) or a < last_end:
            raise ValueError(f"Invalid seed span ({onset_s}, {offset_s}) for signal length {n}")
        bounds.append((a, b))
        last_end = b

    if consistent_polarity:
        pos_sum = sum(float(np.max(signal[a:b])) for a, b in bounds)
        neg_sum = sum(float(-np.min(signal[a:b])) for a, b in bounds)
        if pos_sum >= neg_sum:
            polarity = "peak"
            refs = [a + int(np.argmax(signal[a:b])) for a, b in bounds]
        else:
            polarity = "valley"
            refs = [a + int(np.argmin(signal[a:b])) for a, b in bounds]
    else:
        polarity = "absmax"
        refs = [a + int(np.argmax(np.abs(signal[a:b]))) for a, b in bounds]

    states = np.array(
        [[float(ref), float(max(1, ref - a)), float(max(1, b - ref))] for ref, (a, b) in zip(refs, bounds)],
        dtype=float,
    )
    return states, polarity
