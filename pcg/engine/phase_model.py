"""Evidence for the two alternating phases of a cardiac cycle."""
import numpy as np

from .frame_model import FRAME_RATE, peak_features


def phase_features(times, spectra, probabilities=None, *, evidence=None):
    """Compare candidate timing, spectral shape and frame evidence across nearby cycles."""
    frames = np.rint(times * FRAME_RATE).astype(int)
    idx = np.arange(len(times))
    # Summarize the sound, its attack and its decay in three frequency ranges.
    def sample(offset):
        return spectra[np.clip(frames[:, None] + offset, 0, len(spectra) - 1)].mean(axis=1)

    centre = sample(np.arange(-2, 3))
    bands = [np.column_stack([a.mean(axis=1) for a in np.array_split(x, 3, axis=1)])
             for x in (centre, sample(np.arange(-8, -3)), sample(np.arange(4, 9)))]
    shape = np.column_stack(bands)
    if evidence is None:
        evidence = peak_features(times, probabilities)
    evidence = evidence[:, :2]
    features = [shape, evidence]
    aligned = np.clip(idx[:, None] + np.arange(-6, 7, 2), 0, len(idx) - 1)
    contrast = np.column_stack((shape, evidence))
    for step in (-2, -1, 1, 2):
        other = np.clip(idx + step, 0, len(idx) - 1)
        gap = np.abs(times - times[other])
        features.extend([gap, evidence[other], np.mean(abs(centre - centre[other]), axis=1)])
        if abs(step) == 1:
            # Compare the spread of alternating intervals and the acoustic contrast
            # to the opposite phase. Median pooling tolerates a stray candidate.
            typical = np.median(gap[aligned], axis=1)
            spread = np.median(abs(gap[aligned] - typical[:, None]), axis=1)
            features.extend([typical, spread, shape - shape[other],
                             np.median((contrast - contrast[other])[aligned], axis=1)])
    return np.column_stack(features)
