"""Offline MAP decoding of frozen acoustic probabilities on a cycle timing grid."""

from pathlib import Path

import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter1d

from . import state_baseline as state

OUT = Path("outputs/rhythm")
DISPLACEMENT_OUT = Path("outputs/displacement")
STEP = 2 / state.fm.FRAME_RATE
RR = np.arange(13, 91)  # grid units of 20 ms
DELAY = np.arange(5, 24)
MISSING = -2.0


def acoustic_scores(probs):
    """Center evidence in log odds. The competing missing-sound state has constant score."""
    p = gaussian_filter1d(probs[:, 1:].astype(float), 2, axis=0, mode="nearest")[::2]
    # A small uniform contamination bounds the influence of saturated CNN predictions.
    p = 0.01 + 0.98 * p
    return np.log(p / (1 - p))


def cycle_scores():
    """Soft duration prior from the CirCor training split, in seconds."""
    expected = 0.3475 * np.sqrt(RR[:, None] * STEP) - 0.0173
    residual = (DELAY * STEP - expected) / 0.04
    return np.where(DELAY < RR[:, None], -np.log1p(residual**2 / 2), -np.inf)


@njit(cache=True)
def _spread(scores, indices, cost):
    """Max over all predecessors with a Laplace increment, in two linear sweeps."""
    for i in range(1, len(scores)):
        if scores[i - 1] - cost > scores[i]:
            scores[i] = scores[i - 1] - cost
            indices[i] = indices[i - 1]
    for i in range(len(scores) - 2, -1, -1):
        if scores[i + 1] - cost > scores[i]:
            scores[i] = scores[i + 1] - cost
            indices[i] = indices[i + 1]


@njit(cache=True)
def _offset_scores(events, t, margin, penalties, values, offsets):
    """Best shared displacement of S1 and S2 for each delay and upper bound.

    A cycle owns [t - margin, t + RR - margin). Prefix maxima let all
    durations reuse the same search while keeping successive beats ordered.
    """
    for j, delay in enumerate(DELAY):
        best = -np.inf
        shift = 0
        for k in range(len(penalties)):
            first = t + k - margin
            second = first + delay
            score = -penalties[k]
            if 0 <= first < len(events):
                score += max(events[first, 0], MISSING)
            if 0 <= second < len(events):
                score += max(events[second, 1], MISSING)
            if score > best:
                best = score
                shift = k - margin
            values[j, k] = best
            offsets[j, k] = shift


@njit(cache=True)
def _viterbi(events, prior, jump_cost, penalties):
    # A state at t describes a cycle starting at t, ending at t + RR[i].
    # Store only the last maximum cycle length of scores, plus compact backpointers.
    n = len(events)
    nr, nd = prior.shape
    ring = np.empty((RR[-1], nr, nd))
    margin = penalties.shape[1] // 2
    parent = np.empty((n + margin, nr, nd), np.int16)
    prev = np.empty_like(prior)
    best = -np.inf
    end = row = col = 0
    values = np.empty((nd, penalties.shape[1]))
    offsets = np.empty(values.shape, np.int64)
    for t in range(margin + 1 - RR[-1], n + margin):
        if t > margin:
            jump = -np.inf
            source = 0
            for i in range(nr):
                for j in range(nd):
                    prev[i, j] = ring[(t - RR[i]) % len(ring), i, j]
                    parent[t, i, j] = i * nd + j
                    if prev[i, j] > jump:
                        jump = prev[i, j]
                        source = i * nd + j
            # A uniform jump component competes with the two Laplace increments.
            for i in range(nr):
                _spread(prev[i], parent[t, i], 0.8)
            for j in range(nd):
                _spread(prev[:, j], parent[t, :, j], 0.45)
            for i in range(nr):
                for j in range(nd):
                    if jump - jump_cost > prev[i, j]:
                        prev[i, j] = jump - jump_cost
                        parent[t, i, j] = source
        else:
            prev.fill(0.0)

        _offset_scores(events, t, margin, penalties[max(0, min(t, len(penalties) - 1))], values, offsets)
        current = ring[t % len(ring)]
        for i in range(nr):
            for j in range(nd):
                limit = min(RR[i] - DELAY[j] - 1, penalties.shape[1] - 1)
                if t + RR[i] <= margin or limit < 0:
                    current[i, j] = -np.inf
                    continue
                s = prev[i, j] + prior[i, j] + values[j, limit]
                current[i, j] = s
                if t + RR[i] >= n + margin and s > best:
                    best, end, row, col = s, t, i, j

    path = []
    while True:
        _offset_scores(events, end, margin, penalties[max(0, min(end, len(penalties) - 1))], values, offsets)
        limit = min(RR[row] - DELAY[col] - 1, penalties.shape[1] - 1)
        path.append((end, RR[row], DELAY[col], offsets[col, limit]))
        if end <= margin:
            break
        row, col = divmod(parent[end, row, col], nd)
        end -= RR[row]
    return path[::-1]


def decode_offsets(probs, *, jump_cost=np.inf, penalties=None):
    """Return centers and (nominal S1, period, S2 delay, beat displacement) in seconds."""
    if penalties is None:
        penalties = np.log1p((np.arange(-5, 6) / 2.0) ** 2)
    penalties = np.atleast_2d(np.asarray(penalties, dtype=float))
    if penalties.ndim != 2 or penalties.shape[1] % 2 != 1 or len(penalties) not in (1, (len(probs) + 1) // 2):
        raise ValueError("Expected an odd-length penalty vector or one per 20 ms frame")
    if (
        not np.isfinite(penalties[:, penalties.shape[1] // 2]).all()
        or np.isnan(penalties).any()
        or np.any(penalties < 0)
    ):
        raise ValueError("Expected nonnegative costs and a finite zero-displacement cost")
    if probs.ndim != 2 or probs.shape[1] != 3:
        raise ValueError("Expected frame probabilities in other/S1/S2 order")
    if not len(probs):
        return (np.empty(0), np.empty(0)), np.empty((0, 4))
    scores = acoustic_scores(probs)
    path = np.asarray(_viterbi(scores, cycle_scores(), jump_cost, penalties))

    def observed(times, channel):
        times = times[(times >= 0) & (times < len(scores))]
        return times[scores[times, channel] > MISSING] * STEP

    first = path[:, 0] + path[:, 3]
    return (observed(first, 0), observed(first + path[:, 2], 1)), path * STEP


def decode(probs, *, jump_cost=2.5):
    """Original model with each observed beat locked to its nominal start."""
    sounds, path = decode_offsets(probs, jump_cost=jump_cost, penalties=np.zeros(1))
    return sounds, path[:, :3]


def displacement_predictions(spec, probs):
    locked = np.full(11, np.inf)
    locked[5] = 0.0
    return {
        "locked": decode_offsets(probs, penalties=locked)[0],
        "offset": decode_offsets(probs)[0],
        "offset_jump": decode_offsets(probs, jump_cost=2.5)[0],
    }


def analyze_offsets(wav):
    """Decode a WAV using the frozen production network and smooth latent rhythm."""
    return decode_offsets(state.probabilities(wav))


def analyze(wav):
    return decode(state.probabilities(wav))


def predictions(spec, probs):
    return {
        "shipped": state.centers(state.states(probs)),
        "independent": decode(probs, jump_cost=0.0)[0],
        "rhythm": decode(probs, jump_cost=np.inf)[0],
        "robust": decode(probs)[0],
    }


def training_statistics():
    """Reproduce the prior fit using consecutive, fully annotated CirCor training cycles."""
    from .unified_partial import fp, sources

    rows = []
    for _, manual, ref in sources():
        if manual:
            continue
        spans = fp.circor.load_tsv(ref)
        first = np.asarray(fp.circor.s1_centers(spans))
        second = np.asarray(fp.circor.s2_centers(spans))
        for a, b in fp.circor.labeled_windows(spans):
            times = first[(first >= a) & (first <= b)]
            for i, j, k in zip(times, times[1:], times[2:]):
                s = second[(second > i) & (second < j)]
                t = second[(second > j) & (second < k)]
                if len(s) == len(t) == 1:
                    rows.append((j - i, s[0] - i, abs(k - 2 * j + i), abs((t[0] - j) - (s[0] - i))))
    rr, delay, dr, dd = np.asarray(rows).T
    print(len(rows), "cycle pairs, slope/intercept", np.polyfit(np.sqrt(rr), delay, 1))
    print("Median absolute changes (seconds)", np.median(dr), np.median(dd))


if __name__ == "__main__":
    training_statistics()
