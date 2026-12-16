"""Historical S2 delay adjustment for reproducing pre-simplification benchmarks."""

import numpy as np

from pcg.engine import frame_model as fm


def with_delay(times, features, probabilities):
    acoustic = fm.recording_evidence(times, features, probabilities)
    return np.clip(acoustic + timing_only(times, features, probabilities), -1, 1)


def timing_only(times, features, probabilities):
    first = fm.find_peaks(probabilities[:, 1], height=0.8, distance=20)[0]
    second = fm.find_peaks(probabilities[:, 2], height=0.7, distance=20)[0]
    if min(len(first), len(second)) < 5:
        return 0.0
    frames = np.clip(np.rint(times * fm.FRAME_RATE).astype(int), 0, len(features) - 1)
    return _s2_support(frames, first, second, probabilities)


def _s2_support(frames, first, second, probabilities):
    """Learn S1-to-S2 delay and spread from confident pairs in this recording."""
    # Each index is a 10 ms frame. Only use S2s inside a complete cycle.
    following = np.minimum(second.searchsorted(first[:-1]), len(second) - 1)
    delay = second[following] - first[:-1]
    cycle = np.diff(first)
    # A single delay template is unreliable across a large change of tempo.
    slow, fast = np.percentile(cycle, [90, 10])
    if slow > 1.25 * fast:
        return np.zeros(len(frames))
    valid = (delay >= 12) & (delay <= 42) & (delay < cycle - 8) & (cycle <= 150)
    if valid.sum() < 4:
        return np.zeros(len(frames))
    lag = np.median(delay[valid])
    deviation = np.median(np.abs(delay[valid] - lag))
    width = np.clip(2 * deviation + 2, 4, 9)
    offsets = np.arange(10, 46)
    weights = np.exp(-0.5 * ((offsets - lag) / width) ** 2)
    positions = frames[:, None] + offsets
    evidence = probabilities[np.minimum(positions, len(probabilities) - 1), 2]
    support = np.max(evidence * (positions < len(probabilities)) * weights, axis=1)
    return np.where(frames + lag < len(probabilities), support - 0.45, 0) * valid.mean()
