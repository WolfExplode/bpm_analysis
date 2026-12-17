"""Classify candidate heart sounds using their shape and local rhythm."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter
from scipy.special import expit, logit

from .frame_model import FRAME_RATE, peak_features, recording_evidence, s1_frame_peaks
from .peak_utils import PeakType
from .phase_model import phase_features


def _rhythm_features(times, level, incumbent, shape, gaps):
    """Compare nearby candidates and measure how consistently each possible cycle repeats."""
    index = np.arange(len(times))
    last = len(times) - 1
    before, after = gaps[-1], gaps[1]
    features = []
    for offset in (-2, -1, 1, 2):
        other = np.clip(index + offset, 0, last)
        features.extend((incumbent[other], before[other], after[other]))
        features.extend((shape - shape[other]).T)

    costs = []
    for period in gaps.values():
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
        costs.append(np.where((period < 0.2) | (period > 1.65), 20, cost))

    best_period = np.stack(list(gaps.values()))[np.argmin(costs, axis=0), index]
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
    gaps = {}
    for offset in (-3, -2, -1, 1, 2, 3):
        other = np.clip(index + offset, 0, len(peaks) - 1)
        interval = np.abs(times - times[other])
        gaps[offset] = interval
        ratio = np.log((amplitude + floor) / (amplitude[other] + floor))
        features.extend((interval, ratio, median_filter(interval, size=13, mode="nearest")))
    # Contrast the two alternating sound families over several neighbouring cycles.
    # The median rejects an occasional missed peak or incorrect pair.
    aligned = np.clip(index[:, None] + np.arange(-4, 5, 2), 0, len(peaks) - 1)
    typical_level = np.median(level[aligned], axis=1)
    typical_seed = np.median(incumbent[aligned], axis=1)
    for step in (-1, 1):
        # Both directions use the same level and seed columns in the trained model.
        features.extend((np.median(gaps[step][aligned], axis=1), typical_level, typical_seed))
    shape = []
    for seconds in (-0.06, -0.03, -0.015, 0.015, 0.03, 0.06):
        pos = np.clip(peaks + round(seconds * sample_rate), 0, len(signal) - 1)
        shape.append(np.log((signal[pos] + floor) / (amplitude + floor)))
    features.extend(shape)
    features.extend(_rhythm_features(times, level, incumbent, np.column_stack(shape), gaps))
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
    """Find the highest scoring beat sequence. Optional interval costs must be nonnegative."""
    min_rr, restart_gap = 0.18, 1.6  # seconds
    tolerance, slope, max_cost = 0.07, 4.0, 2.5  # penalty for absolute log RR change

    # Column zero starts a segment. Columns 1..12 link to that many candidates back.
    # Putting the start first preserves its priority on ties.
    n = len(times)
    offsets = np.arange(1, 13)
    previous = np.arange(n)[:, None] - offsets
    restart = times.searchsorted(times - restart_gap)
    safe_previous = np.maximum(0, previous)
    intervals = times[:, None] - times[safe_previous]
    # Restarting already includes the best path before the gap, without any RR
    # penalty. A link to an earlier candidate can never improve on that start.
    valid = (previous >= restart[:, None]) & (intervals >= min_rr)
    log_rr = np.log(np.maximum(min_rr, intervals))
    reward = scores + 1.0
    edge_reward = reward[:, None]
    if interval_cost is not None:
        edge_reward = edge_reward - interval_cost(intervals)

    paths = np.full((n, len(offsets) + 1), -np.inf)
    parent = np.zeros_like(paths, dtype=int)
    # Best score, endpoint and column for each prefix, including the empty path.
    prefix = [(0.0, -1, 0)]
    for i in range(n):
        paths[i, 0] = prefix[restart[i]][0] + reward[i]
        j = safe_previous[i]
        # The first interval in a segment has no previous RR to compare with.
        choices = paths[j]
        change = np.abs(log_rr[i, :, None] - log_rr[j])
        choices[:, 1:] -= np.clip(slope * (change - tolerance), 0, max_cost)
        parent[i, 1:] = choices.argmax(axis=1)
        paths[i, 1:] = np.where(valid[i], choices.max(axis=1) + edge_reward[i], -np.inf)

        column = paths[i].argmax()
        best = paths[i, column]
        prefix.append((best, i, column) if best > prefix[-1][0] else prefix[-1])

    selected = np.zeros(n, dtype=bool)
    _, i, column = prefix[-1]
    while i >= 0:
        selected[i] = True
        if column:
            i, column = i - column, parent[i, column]
        else:
            _, i, column = prefix[restart[i]]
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
        scores = scores + evidence_weight * np.clip(logit(s1), -evidence_clip, evidence_clip)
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


def _shapes(envelope, positions, half):
    """Zero-mean, unit-norm envelope windows of 2*half+1 samples; NaN rows near the edges."""
    out = np.full((len(positions), 2 * half + 1), np.nan)
    for row, pos in enumerate(positions):
        if half <= pos < len(envelope) - half:
            w = np.asarray(envelope[pos - half:pos + half + 1], dtype=float)
            w = w - w.mean()
            norm = np.linalg.norm(w)
            if norm > 0:
                out[row] = w / norm
    return out


def refine_s2_by_template(selected, pairs, candidates, envelope, sample_rate, *, half_sec=0.09,
                          min_similarity=0.65, margin=0.25, fill=False, min_templates=6):
    """Re-pick each cycle's S2 by similarity to this recording's typical S2 envelope shape.

    The template is the median shape of the current S2s, so it follows the recording's own
    S2 morphology. A cycle's S2 moves to another candidate in the systolic window only if that
    candidate resembles the template (>= min_similarity) and beats the current S2 by margin.
    With fill, a cycle without an S2 gains the best candidate that passes min_similarity.
    S1s never change. Returns the new (s1, s2) pairs.
    """
    if len(pairs) < min_templates:
        return pairs
    half = round(half_sec * sample_rate)
    current = dict(pairs)
    s2s = np.asarray(list(current.values()), dtype=np.intp)
    shapes = _shapes(envelope, s2s, half)
    shapes = shapes[~np.isnan(shapes).any(axis=1)]
    if len(shapes) < min_templates:
        return pairs
    template = np.median(shapes, axis=0)
    norm = np.linalg.norm(template)
    if norm == 0:
        return pairs
    template /= norm
    candidates = np.setdiff1d(np.asarray(candidates, dtype=np.intp), np.asarray(selected, dtype=np.intp))
    out = []
    for i, start in enumerate(selected):
        end = selected[i + 1] if i + 1 < len(selected) else len(envelope)
        lo, hi = np.searchsorted(candidates, [start + 0.065 * sample_rate, min(end, start + 0.45 * sample_rate)])
        options = candidates[lo:hi]
        old = current.get(int(start))
        if not len(options):
            if old is not None:
                out.append((int(start), int(old)))
            continue
        sims = _shapes(envelope, options, half) @ template
        best = int(np.nanargmax(sims)) if not np.isnan(sims).all() else -1
        if old is None:
            if fill and best >= 0 and sims[best] >= min_similarity:
                out.append((int(start), int(options[best])))
            continue
        old_sim = float(_shapes(envelope, [old], half)[0] @ template)
        if best >= 0 and sims[best] >= min_similarity and (
                np.isnan(old_sim) or sims[best] > old_sim + margin):
            out.append((int(start), int(options[best])))
        else:
            out.append((int(start), int(old)))
    return out


def apply_s1_classifier(raw_peaks, envelope, sample_rate, first_sounds, analysis_data, frame_probs=None,
                        candidate_threshold=1.0, evidence_weight=0.0, evidence_clip=np.inf,
                        frame_spectra=None, s2_template=None):
    """Update Pass 2 peak markers, scores and cycle seeds from the same decision.

    s2_template, when a dict of refine_s2_by_template keyword arguments, re-picks S2s by
    similarity to the recording's own S2 template.
    """
    refined = refine_s1_candidates(
        raw_peaks, envelope, sample_rate, first_sounds, analysis_data.get("s1_s2_pairs") or [],
        frame_probs, candidate_threshold, evidence_weight, evidence_clip, frame_spectra,
    )
    if refined is None:
        return first_sounds
    selected, pairs, peaks, probabilities = refined
    if s2_template is not None:
        pairs = refine_s2_by_template(selected, pairs, peaks, envelope, sample_rate, **s2_template)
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
