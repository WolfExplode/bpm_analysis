"""Compare frozen production classifiers with one shared time-varying timing prior."""

from pathlib import Path

import numpy as np

from pcg.engine import sound_classifier as sc
from pcg.engine.config import DEFAULT_PARAMS
from pcg.engine.frame_model import FRAME_RATE

from . import rhythm, uncertainty

OUT = Path("outputs/frozen")


def candidate_scores(raw, env, sr, first, probs, spec):
    """Use production candidate inputs, excluding downstream corrections and extra priors."""
    peaks = np.unique(raw).astype(np.intp)
    extra = sc.frame_candidates(peaks, env, sr, probs, DEFAULT_PARAMS["s1_frame_candidate_threshold"])
    peaks = np.union1d(peaks, extra)
    times = peaks / float(sr)
    if not len(times):
        return times, times, times
    evidence = sc.peak_features(times, probs)
    s1 = sc.classify_sounds(peaks, env, sr, first, probs, evidence)
    phase = sc._combine_phase_scores(times, spec, evidence, s1)
    return times, s1, phase


def fuse(probs, times, scores):
    """Apply the nearest peak's S1 log odds with a Gaussian taper in frame time."""
    if not len(times):
        return probs
    frames = np.arange(len(probs)) / FRAME_RATE
    right = times.searchsorted(frames).clip(max=len(times) - 1)
    left = np.maximum(0, right - 1)
    nearest = np.where(abs(frames - times[left]) < abs(frames - times[right]), left, right)
    distance = frames - times[nearest]
    weight = np.exp(-0.5 * (distance / 0.040) ** 2)
    # Non-S1 includes both S2 and background. Preserve their conditional ratio.
    updated = probs.astype(float)
    updated[:, 1] *= np.exp(weight * scores[nearest])
    return updated / updated.sum(axis=1, keepdims=True)


def predictions(inputs):
    probs = inputs["probs"]
    times, s1, phase = candidate_scores(
        inputs["raw"], inputs["env"], int(inputs["sr"]), inputs["first"], probs, inputs["spec"]
    )
    _, initial = rhythm.decode_offsets(probs)
    costs = uncertainty.penalties(uncertainty.varying_curve(probs, initial)[:, None])
    evidence = {"varying": probs, "s1": fuse(probs, times, s1), "phase": fuse(probs, times, phase)}
    return {name: rhythm.decode_offsets(q, penalties=costs)[0] for name, q in evidence.items()}
