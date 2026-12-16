"""Estimate one displacement scale per recording, conditional on the first-pass rhythm."""

from pathlib import Path

import numpy as np
from scipy.special import softmax

from . import rhythm

OUT = Path("outputs/uncertainty")
VARYING_OUT = Path("outputs/varying")
SHIFTS = np.arange(-5, 6)
SCALES = np.geomspace(0.005, 0.320, 49)


def penalties(scale):
    return np.log1p((SHIFTS * rhythm.STEP / scale) ** 2)


def _likelihood(probs, path):
    """Marginalize offsets within complete cycles, with a log-normal prior on scale."""
    start, period, delay = np.rint(path[:, :3] / rhythm.STEP).astype(int).T
    n = (len(probs) + 1) // 2
    complete = (start + SHIFTS[0] >= 0) & (start + period + SHIFTS[0] <= n)
    table = np.ones((len(path), len(SCALES)))
    if not complete.any():
        return table

    first = start[complete, None] + SHIFTS
    second = first + delay[complete, None]
    valid = second < (start[complete] + period[complete] + SHIFTS[0])[:, None]
    scores = np.maximum(rhythm.acoustic_scores(probs), rhythm.MISSING)
    evidence = np.exp(scores[first, 0] + scores[np.minimum(second, n - 1), 1])
    # Normalize each candidate prior on exactly the offsets allowed by this cycle.
    weights = np.exp(-penalties(SCALES[:, None])).T
    table[complete] = ((evidence * valid) @ weights) / (valid @ weights)
    return table


def estimate_scale(probs, path):
    likelihood = _likelihood(probs, path)
    log_prior = -0.5 * np.log2(SCALES / 0.040) ** 2
    posterior = softmax(log_prior + np.log(likelihood).sum(axis=0))
    return float(np.exp(posterior @ np.log(SCALES)))


def _refine(probs, initial):
    scale = estimate_scale(probs, initial)
    return (*rhythm.decode_offsets(probs, penalties=penalties(scale)), scale)


def decode(probs):
    """Return observed centers, latent path and estimated Cauchy scale in seconds."""
    _, initial = rhythm.decode_offsets(probs)
    return _refine(probs, initial)


def analyze(wav):
    return decode(rhythm.state.probabilities(wav))


def benchmark(job, *, worker):
    """Attach the scale to each benchmark row without passing labels to the estimator."""
    scales = {}

    def predict(spec, probs):
        fixed, initial = rhythm.decode_offsets(probs)
        adaptive, _, scale = _refine(probs, initial)
        scales.update(offset=40.0, narrow=10.0, adaptive=1000 * scale)
        return {
            "offset": fixed,
            "narrow": rhythm.decode_offsets(probs, penalties=penalties(0.010))[0],
            "adaptive": adaptive,
        }

    rows = worker(job, predictor=predict)
    return [(*row, scales.get(row[3])) for row in rows]


def smooth_scales(likelihood, reset=1 / 12):
    """Forward-backward smoothing with a persistent scale and occasional prior redraws."""
    prior = softmax(-0.5 * np.log2(SCALES / 0.040) ** 2)
    forward = np.empty_like(likelihood, dtype=float)
    predicted = prior
    for i, evidence in enumerate(likelihood):
        filtered = predicted * evidence
        forward[i] = filtered / filtered.sum()
        predicted = (1 - reset) * forward[i] + reset * prior
    backward = np.ones_like(prior)
    for i in reversed(range(len(likelihood))):
        forward[i] *= backward
        forward[i] /= forward[i].sum()
        future = backward * likelihood[i]
        backward = (1 - reset) * future + reset * (prior @ future)
        backward /= backward.max()
    return np.exp(forward @ np.log(SCALES))


def varying_curve(probs, initial):
    """Frame-specific scales computed exclusively from the initial CNN trajectory."""
    if not len(initial):
        return np.empty(0)
    scales = smooth_scales(_likelihood(probs, initial))
    grid = np.arange((len(probs) + 1) // 2) * rhythm.STEP
    return np.interp(grid, initial[:, 0], scales)


def _varying(probs, initial):
    if not len(initial):
        return (np.empty(0), np.empty(0)), initial, np.empty(0)
    grid = np.arange((len(probs) + 1) // 2) * rhythm.STEP
    curve = varying_curve(probs, initial)
    sounds, path = rhythm.decode_offsets(probs, penalties=penalties(curve[:, None]))
    return sounds, path, np.interp(path[:, 0], grid, curve)


def analyze_varying(wav):
    """Return centers, refined trajectory and displacement scale per refined cycle in seconds."""
    probs = rhythm.state.probabilities(wav)
    return _varying(probs, rhythm.decode_offsets(probs)[1])


def varying_benchmark(job, *, worker):
    scales = {}

    def predict(spec, probs):
        _, initial = rhythm.decode_offsets(probs)
        varying, _, curve = _varying(probs, initial)
        mean = np.exp(np.log(curve).mean()) if len(curve) else 0.040
        scales.update(varying=mean * 1000, matched=mean * 1000)
        return {"varying": varying, "matched": rhythm.decode_offsets(probs, penalties=penalties(mean))[0]}

    rows = worker(job, predictor=predict)
    return [(*row, scales.get(row[3])) for row in rows]
