"""Measure the S1 precision/recall tradeoff from discouraging very short cycles."""

import numpy as np

from pcg.engine import sound_classifier as sc
from . import frame_prior as fp
from .fit_ablation import context_features
from .local_s1_groups import irregular_windows, transition_windows
from .transition import center, directional_prior

VARIANTS = ("centered", "refit", "margin", "short", "short_margin")


def short_cost(intervals):
    """Subtract 1.5 score units at 250 ms, with no penalty at or above 300 ms."""
    return 30 * np.maximum(0, 0.30 - intervals)


def detect(raw, env, sr, probs, spec, variants):
    if probs is None or not len(probs):
        raise ValueError("The experiment requires the frame model")
    threshold = fp.DEFAULT_PARAMS["s1_frame_candidate_threshold"]
    peaks = np.union1d(raw, sc.frame_candidates(raw, env, sr, probs, threshold))
    if not len(peaks):
        for name in variants:
            yield name, peaks, []
        return

    times = peaks / sr
    features = context_features(peaks, env, sr, peaks[:0], probs, spec)
    _, support, _ = fp.frame_seeds(peaks, sr, probs)
    first, second = directional_prior(times, probs)
    prior = first - second + support
    scores, decoded = {}, {}
    for name in variants:
        model = "transition" if name == "centered" else "live"
        if model not in scores:
            scores[model] = sc._tree_scores(features, fp.study_model(model)) + prior
        cost = short_cost if name in ("short", "short_margin") else None
        if (model, cost) not in decoded:
            mask = sc._decode_cycles(times, scores[model], interval_cost=cost)
            decoded[model, cost] = center(peaks[mask], raw, sr)
        selected = decoded[model, cost]
        margins = dict(after=0.10, before=0.08) if name in ("margin", "short_margin") else {}
        yield name, selected, fp.frame_pairs(selected, raw, sr, probs, **margins)


if __name__ == "__main__":
    fp.benchmark(VARIANTS, detect, __doc__, transition_windows, irregular_selector=irregular_windows)
