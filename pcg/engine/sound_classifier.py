"""Classify candidate heart sounds using their shape and local rhythm."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter
from scipy.special import expit

from .frame_model import FRAME_RATE, peak_features, recording_evidence, s1_frame_peaks
from .peak_utils import PeakType
from .phase_model import phase_features


def _rhythm_features(times, level, incumbent, shape):
    """Compare nearby candidates and measure how consistently each possible cycle repeats."""
    index = np.arange(len(times))
    last = len(times) - 1
    before = times - times[np.maximum(0, index - 1)]
    after = times[np.minimum(last, index + 1)] - times
    features = []
    for offset in (-2, -1, 1, 2):
        other = np.clip(index + offset, 0, last)
        features.extend((incumbent[other], before[other], after[other]))
        features.extend((shape - shape[other]).T)

    periods, costs = [], []
    for offset in (-3, -2, -1, 1, 2, 3):
        period = np.abs(times - times[np.clip(index + offset, 0, last)])
        cost = np.zeros(len(times))
        for cycles in (-2, -1, 1, 2):
            expected = times + cycles * period
            right = np.minimum(times.searchsorted(expected), last)
            near = np.stack((np.maximum(0, right - 1), right))
            timing = np.abs(times[near] - expected) / np.maximum(period, 0.18)
            amplitude = np.abs(level[near] - level)
            morphology = np.mean(np.abs(shape[near] - shape), axis=2)
            cost += np.min(
                np.minimum(4, 8 * timing) + 0.35 * np.minimum(3, amplitude) + 0.3 * np.minimum(3, morphology),
                axis=0,
            )
        periods.append(period)
        costs.append(np.where((period < 0.2) | (period > 1.65), 20, cost))

    best_period = np.asarray(periods)[np.argmin(costs, axis=0), index]
    local = median_filter(best_period, size=13, mode="nearest")
    denominator = np.maximum(0.18, local)
    features.extend((local, before / denominator, after / denominator, *costs))
    for direction in (-1, 1):
        expected = times + direction * local
        right = np.minimum(times.searchsorted(expected), last)
        left = np.maximum(0, right - 1)
        residual = times[right] - times - direction * local
        left_residual = times[left] - times - direction * local
        other = np.where(np.abs(left_residual) < np.abs(residual), left, right)
        features.extend((level[other] - level, incumbent[other], (times[other] - times - direction * local) / denominator))
    return features


def sound_features(peaks, envelope, sample_rate, first_sounds, frame_probs=None, *, evidence=None):
    """One feature row per chronological candidate, using seconds and relative amplitudes.

    The last columns use precomputed peak evidence when supplied. Otherwise
    derive them from frame probabilities, or use NaN for missing frames.
    """
    peaks = np.asarray(peaks, dtype=np.int64)
    signal = np.asarray(envelope)
    times = peaks / float(sample_rate)
    index = np.arange(len(peaks))
    amplitude = signal[peaks]
    local_level = median_filter(amplitude, size=15, mode="nearest")
    floor = max(float(amplitude.max()) * 1e-8, np.finfo(float).tiny)
    level = np.log((amplitude + floor) / (local_level + floor))
    incumbent = np.isin(peaks, first_sounds).astype(float)
    features = [level, incumbent]
    for offset in (-3, -2, -1, 1, 2, 3):
        other = np.clip(index + offset, 0, len(peaks) - 1)
        interval = np.abs(times - times[other])
        ratio = np.log((amplitude + floor) / (amplitude[other] + floor))
        features.extend((interval, ratio, median_filter(interval, size=13, mode="nearest")))
    # Contrast the two alternating sound families over several neighbouring cycles.
    # The median rejects an occasional missed peak or incorrect pair.
    for step in (-1, 1):
        other = np.clip(index + step, 0, len(peaks) - 1)
        gap = np.abs(times - times[other])
        for values in (gap, level, incumbent):
            aligned = [values[np.clip(index + shift, 0, len(peaks) - 1)] for shift in (-4, -2, 0, 2, 4)]
            features.append(np.median(aligned, axis=0))
    shape = []
    for seconds in (-0.06, -0.03, -0.015, 0.015, 0.03, 0.06):
        pos = np.clip(peaks + round(seconds * sample_rate), 0, len(signal) - 1)
        shape.append(np.log((signal[pos] + floor) / (amplitude + floor)))
    features.extend(shape)
    features.extend(_rhythm_features(times, level, incumbent, np.column_stack(shape)))
    if evidence is None:
        evidence = peak_features(times, frame_probs)
    features.extend(evidence.T)
    return np.column_stack(features)


@lru_cache(maxsize=2)
def _model(filename="s1_classifier.npz"):
    with np.load(Path(__file__).with_name(filename), allow_pickle=False) as data:
        return {name: data[name] for name in data.files}


def classify_sounds(peaks, envelope, sample_rate, first_sounds, frame_probs=None, evidence=None):
    """Predict S1 log odds with the trained additive ensemble of shallow trees."""
    features = sound_features(peaks, envelope, sample_rate, first_sounds, frame_probs, evidence=evidence)
    return _tree_scores(features, _model())


def _tree_scores(features, model):
    """Traverse every tree together, bounding temporary memory on long recordings."""
    trees = np.arange(len(model["feature"]))
    missing_left = model.get("missing_left")
    scores = np.empty(len(features))
    for start in range(0, len(features), 512):
        batch = features[start:start + 512]
        rows = np.arange(len(batch))[:, None]
        node = np.zeros((len(batch), len(trees)), dtype=np.intp)
        for _ in range(model["depth"].item()):
            feature = model["feature"][trees, node]
            value = batch[rows, np.maximum(feature, 0)]
            left = value <= model["threshold"][trees, node]
            if missing_left is not None:
                left = np.where(np.isnan(value), missing_left[trees, node].astype(bool), left)
            child = np.where(left, model["left"][trees, node], model["right"][trees, node])
            node = np.where(feature < 0, node, child)
        # Accumulate in training order including the bias, preserving exact scores.
        bias = np.full(len(batch), model["bias"].item())
        terms = np.column_stack((bias, model["value"][trees, node]))
        scores[start:start + len(batch)] = np.add.accumulate(terms, axis=1)[:, -1]
    return scores


def _combine_phase_scores(times, spectra, evidence, scores):
    """Trust the spectral phase model most when the original classifier is uncertain."""
    weight = np.clip((11 - np.mean(np.abs(scores))) / 5, 0.0, 0.75)
    if weight == 0:
        return scores
    features = phase_features(times, spectra, evidence=evidence)
    phase = _tree_scores(features, _model("phase_model.npz"))
    return scores + weight * (phase - scores)


def _decode_cycles(times, scores, *, interval_cost=None):
    """Find the highest scoring beat sequence with a soft cost for changes in RR."""
    n = len(times)
    # Each edge represents a beat preceded by one of the last 12 candidates.
    offsets = np.arange(1, 13)
    predecessors = np.arange(n)[:, None] - offsets
    previous = np.maximum(0, predecessors)
    intervals = times[:, None] - times[previous]
    valid = (predecessors >= 0) & (intervals >= 0.18) & (intervals <= 2.0)
    # An optional duration cost applies to every edge, including the first pair.
    evidence_by_edge = (scores + 1.0)[:, None]
    if interval_cost is not None:
        evidence_by_edge = evidence_by_edge - interval_cost(intervals)
    log_rr = np.log(np.maximum(0.001, intervals))
    edge_scores = np.full(intervals.shape, -np.inf)
    parent_edge = np.full(intervals.shape, -1, dtype=int)
    best_edge = np.full(n, -1, dtype=int)
    # A segment can restart after a long gap. Prefix scores include the empty path.
    prefix_score = np.zeros(n + 1)
    prefix_end = np.full(n + 1, -1, dtype=int)
    restart = times.searchsorted(times - 1.6)
    start_score = np.zeros(n)
    for i, evidence in enumerate(scores + 1.0):
        start_score[i] = prefix_score[restart[i]] + evidence
        j = previous[i]
        change = np.abs(log_rr[i, :, None] - log_rr[j])
        cost = np.clip(4 * (change - 0.07), 0, 2.5)
        continued = edge_scores[j] - cost
        best = continued.argmax(axis=1)
        value = continued[np.arange(len(offsets)), best]
        parent_edge[i] = np.where(value > start_score[j], best, -1)
        edge_scores[i] = np.where(valid[i], np.maximum(value, start_score[j]) + evidence_by_edge[i], -np.inf)
        edge = edge_scores[i].argmax()
        best_score = start_score[i]
        if edge_scores[i, edge] > best_score:
            best_edge[i] = edge
            best_score = edge_scores[i, edge]
        if best_score > prefix_score[i]:
            prefix_score[i + 1], prefix_end[i + 1] = best_score, i
        else:
            prefix_score[i + 1], prefix_end[i + 1] = prefix_score[i], prefix_end[i]

    selected = np.zeros(n, dtype=bool)
    i = prefix_end[-1]
    while i >= 0:
        edge = best_edge[i]
        while edge >= 0:
            selected[i] = True
            i, edge = previous[i, edge], parent_edge[i, edge]
        selected[i] = True
        i = prefix_end[restart[i]]
    return selected


def frame_candidates(peaks, envelope, sample_rate, frame_probs, threshold):
    """Frame-model S1s with no envelope candidate within 40 ms, placed on the envelope maximum
    within 30 ms. Recovers beats whose envelope peak was merged into noise or a louder sound."""
    if frame_probs is None or threshold >= 1:
        return np.empty(0, dtype=np.intp)
    centre = np.round(s1_frame_peaks(frame_probs, threshold) * (sample_rate / FRAME_RATE)).astype(np.intp)
    reach = round(0.03 * sample_rate)
    added = []
    for c in centre:
        lo, hi = max(0, c - reach), min(len(envelope), c + reach + 1)
        if hi <= lo:
            continue
        snapped = lo + int(np.argmax(envelope[lo:hi]))
        right = np.searchsorted(peaks, snapped)
        near = peaks[max(0, right - 1):right + 1]
        if not len(near) or np.min(np.abs(near - snapped)) > 0.04 * sample_rate:
            added.append(snapped)
    return np.asarray(added, dtype=np.intp)


def score_s1_candidates(peaks, envelope, sample_rate, first_sounds, frame_probs,
                        frame_spectra, evidence_weight, evidence_clip):
    """Return the log odds used by the decoder, sharing one frame measurement per peak."""
    times = peaks / float(sample_rate)
    evidence = peak_features(times, frame_probs)
    scores = classify_sounds(peaks, envelope, sample_rate, first_sounds, frame_probs, evidence)
    if frame_probs is not None and evidence_weight:
        s1 = np.clip(evidence[:, 0], 1e-3, 1 - 1e-3)
        scores = scores + evidence_weight * np.clip(np.log(s1 / (1 - s1)), -evidence_clip, evidence_clip)
    if frame_spectra is not None and frame_probs is not None:
        scores = scores + recording_evidence(times, frame_spectra, frame_probs)
        scores = _combine_phase_scores(times, frame_spectra, evidence, scores)
    return scores


def refine_s1_candidates(raw_peaks, envelope, sample_rate, first_sounds, pairs, frame_probs=None,
                         candidate_threshold=1.0, evidence_weight=0.0, evidence_clip=np.inf,
                         frame_spectra=None):
    """Choose cycle anchors and retain observed S2s inside the newly selected cycles.

    candidate_threshold < 1 adds frame-model S1s that have no envelope candidate;
    evidence_weight adds that multiple of the frame model's S1 log odds, limited to
    +/- evidence_clip, to each score.
    """
    peaks = np.unique(raw_peaks).astype(np.intp)
    extra = frame_candidates(peaks, envelope, sample_rate, frame_probs, candidate_threshold)
    if len(extra):
        peaks = np.union1d(peaks, extra).astype(np.intp)
    if len(peaks) < 4:
        return None
    times = peaks / float(sample_rate)
    scores = score_s1_candidates(peaks, envelope, sample_rate, first_sounds, frame_probs,
                                 frame_spectra, evidence_weight, evidence_clip)
    selected = peaks[_decode_cycles(times, scores)]
    if len(selected) < 2:
        return None
    # When a cycle changes phase, its former S1 can now be its S2.
    observed = np.union1d(first_sounds, [s2 for _, s2 in pairs]).astype(np.intp)
    old_pairs = dict(pairs)
    new_pairs = []
    for i, start in enumerate(selected):
        end = selected[i + 1] if i + 1 < len(selected) else len(envelope)
        old_s2 = old_pairs.get(start)
        if old_s2 is not None and start < old_s2 < end:
            new_pairs.append((int(start), int(old_s2)))
            continue
        lo, hi = np.searchsorted(observed, [start + 0.065 * sample_rate, min(end, start + 0.45 * sample_rate)])
        if hi > lo:
            candidates = observed[lo:hi]
            s2 = candidates[np.argmax(envelope[candidates])]
            new_pairs.append((int(start), int(s2)))
    return selected, new_pairs, peaks, expit(scores)


def apply_s1_classifier(raw_peaks, envelope, sample_rate, first_sounds, analysis_data, frame_probs=None,
                        candidate_threshold=1.0, evidence_weight=0.0, evidence_clip=np.inf,
                        frame_spectra=None):
    """Update Pass 2 peak markers, scores and cycle seeds from the same decision."""
    refined = refine_s1_candidates(
        raw_peaks, envelope, sample_rate, first_sounds, analysis_data.get("s1_s2_pairs") or [],
        frame_probs, candidate_threshold, evidence_weight, evidence_clip, frame_spectra,
    )
    if refined is None:
        return first_sounds
    selected, pairs, peaks, probabilities = refined
    kinds = {int(idx): PeakType.LONE_S1_VALIDATED for idx in selected}
    for s1, s2 in pairs:
        kinds[s1] = PeakType.S1_PAIRED
        kinds[s2] = PeakType.S2_PAIRED
    classifications = analysis_data["peak_classifications"]
    for idx, probability in zip(peaks, probabilities):
        kind = kinds.get(idx, PeakType.NOISE)
        prior = classifications.get(idx)
        score = float(probability)
        decision = "selected as S1" if kind in (PeakType.S1_PAIRED, PeakType.LONE_S1_VALIDATED) else "excluded from S1"
        classifications[idx] = {
            "peak_type": kind.value,
            "sections": [
                {"type": "correction_reason",
                 "text": f"Candidate S1 score {score:.1%}, {decision} by the beat sequence decoder."},
                {"type": "original", "original_debug": prior},
            ],
            "label_scores": {
                "S1": score,
                "S2": 1 - score if kind == PeakType.S2_PAIRED else 0.0,
                "noise": 0.0 if kind == PeakType.S2_PAIRED else 1 - score,
            },
        }
    analysis_data["s1_s2_pairs"] = pairs
    analysis_data["s1_classifier_applied"] = True
    return selected
