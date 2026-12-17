"""Explore independent event tracking on the CirCor development split."""

import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from benchmarking.adapters import circor
from pcg.engine.config import DEFAULT_PARAMS

CACHE = Path("outputs/kalman_events")
SR = DEFAULT_PARAMS["preprocess_target_sample_rate"]


def extract(pair):
    logging.disable(logging.WARNING)
    wav, tsv = pair
    gt = circor.load_tsv(tsv)
    if not circor.s1_centers(gt):
        return
    result = circor.run_analysis(wav, DEFAULT_PARAMS, None)
    if not result.ok:
        raise RuntimeError(wav)
    data = result.analysis_data
    spans = [(a / SR, b / SR, k) for a, b, k, _ in data["pass3_state_boundaries"]]
    np.savez(
        CACHE / (Path(wav).stem + ".npz"),
        s1=circor.s1_centers(spans),
        s2=circor.s2_centers(spans),
        env=np.asarray(data["bandpass_envelope"], dtype=np.float32),
    )


def extract_all():
    CACHE.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(8) as pool:
        list(pool.map(extract, circor.split_recordings(circor.DEFAULT_ROOT)[1]))


def prefer_peak(env, recent, peak, original):
    """Compare centered envelope shapes with the last three same-phase events."""
    half = round(0.09 * SR)
    centers = [round(t * SR) for t in recent[-3:]] + [peak, round(original * SR)]
    if min(centers) < half or max(centers) + half >= len(env):
        return False
    shapes = np.stack([env[i - half : i + half + 1] for i in centers])
    shapes -= shapes.mean(axis=1, keepdims=True)
    shapes /= np.maximum(np.linalg.norm(shapes, axis=1, keepdims=True), 1e-12)
    proposed, existing = shapes[-2:] @ shapes[:-2].mean(axis=0)
    return proposed > 0.65 and proposed > existing + 0.25


def track(events, other, env, kalman=True, relocate=False, template=False):
    """Predict each same-phase event. Require an envelope peak for any change."""
    if len(events) < 4:
        return events.copy()
    output = list(events[:2])
    position = events[1]
    period = events[1] - events[0]
    history = [period]
    # Covariance of [event time, period] in seconds squared.
    a, b, d = 0.018**2, 0.0, 0.05**2
    for index, t in enumerate(events[2:], 2):
        previous = output[-1]
        gap = t - previous
        if not kalman:
            period = float(np.median(history[-4:]))
            position = previous
        forecast = position + period
        steps = 1
        if len(history) >= 2 and 0.3 <= period <= 1.5:
            if abs(gap - 2 * period) < min(0.16, 0.3 * period):
                steps = 2
            move = relocate and 0.065 < abs(t - forecast) < min(0.15, 0.28 * period)
            if steps == 2 or move:
                radius = min(0.075, 0.16 * period)
                lo = max(0, round((forecast - radius) * SR))
                hi = min(len(env), round((forecast + radius) * SR) + 1)
                if hi - lo >= 3:
                    peak = lo + int(np.argmax(env[lo:hi]))
                    candidate = peak / SR
                    if (
                        lo < peak < hi - 1
                        and env[peak] > 0
                        and np.all(abs(other - candidate) > 0.105)
                        and candidate > previous + 0.2
                        and (index + 1 == len(events) or candidate < events[index + 1])
                    ):
                        if steps == 2:
                            output.append(candidate)
                        elif not template or prefer_peak(env, output, peak, t):
                            t = candidate
        output.append(t)
        interval = (t - previous) / steps
        if not 0.25 <= interval <= 1.6 or abs(interval - period) > 0.30 * period:
            position, period = t, interval
            history = [period]
            a, b, d = 0.018**2, 0.0, 0.05**2
            continue
        history.append(interval)
        for _ in range(steps):
            position += period
            a, b, d = a + 2 * b + d + 0.025**2, b + d, d + 0.015**2
        residual = t - position
        k, h = a / (a + 0.018**2), b / (a + 0.018**2)
        position += k * residual
        period += h * residual
        a, b, d = (1 - k) * a, (1 - k) * b, d - h * b
    return np.asarray(output)


def score(pair):
    wav, tsv = pair
    gt = circor.load_tsv(tsv)
    if not circor.s1_centers(gt):
        return []
    name = Path(wav).stem
    with np.load(CACHE / (name + ".npz")) as data:
        first, second, env = data["s1"], data["s2"], data["env"]
    rows = []
    for sound, events, other, labels in [
        ("S1", first, second, circor.s1_centers(gt)),
        ("S2", second, first, circor.s2_centers(gt)),
    ]:
        for method, pred in [
            ("native", events),
            ("median", track(events, other, env, False)),
            ("kalman", track(events, other, env)),
            ("kalman_move", track(events, other, env, True, True)),
            ("median_move", track(events, other, env, False, True)),
            ("kalman_shape", track(events, other, env, True, True, True)),
            ("median_shape", track(events, other, env, False, True, True)),
        ]:
            inside = circor.filter_to_windows(pred.tolist(), circor.labeled_windows(gt))
            for tol, counts in circor.score_file(labels, inside, [], [0.06, 0.1]).items():
                rows.append((name, sound, method, round(tol * 1000), counts["tp"], counts["fn"], counts["fp"]))
    return rows


if __name__ == "__main__":
    import sys
    import pandas as pd

    if "--cached" not in sys.argv:
        extract_all()
    rows = [row for pair in circor.split_recordings(circor.DEFAULT_ROOT)[1] for row in score(pair)]
    df = pd.DataFrame(rows, columns="record sound method ms tp fn fp".split())
    df.to_csv(CACHE.parent / "kalman-per-record.csv", index=False)
    summary = df.groupby(["sound", "ms", "method"])[["tp", "fn", "fp"]].sum()
    summary["errors"] = summary.fn + summary.fp
    print(summary)
    summary.to_csv("research/reports/kalman-events.csv")
