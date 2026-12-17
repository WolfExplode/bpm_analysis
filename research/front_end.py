"""Compare front-end settings with frozen acoustic and timing classifiers."""

import argparse
import csv
import logging
import multiprocessing as mp
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np

from pcg.engine import sound_classifier as sc

from pcg.engine.audio_preprocessing import _calculate_dynamic_noise_floor
from .preliminary import cache, phase, score, uc
from .sensitivity import detect, sample

OUT = Path("outputs/front_end")
THRESHOLDS = {f"frame{x}": dict(s1_frame_candidate_threshold=x / 100) for x in (34, 36, 40, 45, 50, 60)}
PLACEMENT = {f"frame{x}": x / 100 for x in (15, 20, 25)}
PLACEMENT.update({f"direct{x}": x / 100 for x in (20, 30, 36)})


def direct(peaks, envelope, sample_rate, frame_probs, threshold):
    """Keep the network's time, with the same 40 ms exclusion around raw peaks."""
    if frame_probs is None or threshold >= 1:
        return np.empty(0, dtype=np.intp)
    centers = np.round(sc.s1_frame_peaks(frame_probs, threshold) * (sample_rate / sc.FRAME_RATE)).astype(np.intp)
    radius = round(0.04 * sample_rate)
    left = peaks.searchsorted(centers - radius)
    right = peaks.searchsorted(centers + radius, side="right")
    return centers[(centers < len(envelope)) & (left == right)]


CONTROL = dict(
    s1_frame_candidate_threshold=0.3,
    preprocess_bandpass_low_hz=30.0,
    min_peak_distance_sec=0.1,
    peak_refine_window_ms=150,
    noise_floor_quantile=0.25,
)
BASE = {**cache.DEFAULT_PARAMS, **CONTROL}
VARIANTS = {
    "floor30": dict(noise_floor_quantile=0.30),
    "space120": dict(min_peak_distance_sec=0.12),
    "center180": dict(peak_refine_window_ms=180),
    "low27": dict(preprocess_bandpass_low_hz=27.0),
    "low24": dict(preprocess_bandpass_low_hz=24.0),
    "low24_space120": dict(preprocess_bandpass_low_hz=24.0, min_peak_distance_sec=0.12),
}


COMBINED = {"floor30_frame36": dict(noise_floor_quantile=0.30, s1_frame_candidate_threshold=0.36)}


def evaluate(job, *, mode):
    group, wav, _, _ = job
    hint = cache.manual._extract_start_bpm(wav.name) if group == "manual" else None
    with np.load(cache.CACHE / group / (wav.name + ".npz")) as z:
        d = dict(z)
    noise = [dict(start=a, end=b) for a, b in d["noise"]]
    predictions = {"baseline": phase.production(d, noise, params=BASE)}
    if mode == "combined":
        for name, changes in COMBINED.items():
            p = {**BASE, **changes}
            result = cache.run.run_analysis(str(wav), p, hint)
            predictions[name] = uc.sounds(result.analysis_data, result.sample_rate)
        return score(job, d, predictions)
    if mode == "placement":
        original = sc.frame_candidates
        for name, threshold in PLACEMENT.items():
            with patch.object(sc, "frame_candidates", direct if name.startswith("direct") else original):
                predictions[name] = phase.production(
                    d, noise, params=dict(BASE, s1_frame_candidate_threshold=threshold)
                )
        return score(job, d, predictions)
    if mode == "frames":
        for name, settings in THRESHOLDS.items():
            predictions[name] = phase.production(d, noise, params={**BASE, **settings})
        return score(job, d, predictions)
    by_cutoff = {}
    for name, changes in VARIANTS.items():
        low = changes.get("preprocess_bandpass_low_hz", BASE["preprocess_bandpass_low_hz"])
        by_cutoff.setdefault(low, {})[name] = changes
    for low, settings in by_cutoff.items():
        p = dict(BASE, preprocess_bandpass_low_hz=low)
        inputs = cache.run.preprocess_audio(str(wav), p, None)
        band, sr, _, _, inverse, clean, audio = inputs
        env = clean if clean is not None else band
        if low == BASE["preprocess_bandpass_low_hz"]:
            np.testing.assert_array_equal(env, d["env"])
            probs, spec = d["probs"], d["spec"]
        else:
            probs, spec = cache.run.analyse_frames(audio, sr)
        for name, changes in settings.items():
            params = {**BASE, **changes}
            prep = inputs
            if "min_peak_distance_sec" in changes or "noise_floor_quantile" in changes:
                floor, troughs = _calculate_dynamic_noise_floor(env, sr, params)
                prep = band, sr, floor, troughs, inverse, clean, audio
            data, segments = detect(hint, params, prep)
            predictions[name] = phase.production(dict(data, probs=probs, spec=spec), segments, params=params)
    return score(job, d, predictions)


def run(mode):
    OUT.mkdir(exist_ok=True, parents=True)
    fitted = {p.stem for p in uc.manual_training()}
    jobs = [
        (g, w, r, w.name in fitted)
        for g, w, r in cache.recordings()
        if g != "fit" and (cache.CACHE / g / (w.name + ".npz")).exists()
    ]
    jobs.sort(key=lambda job: (job[0] != "manual", -job[1].stat().st_size))
    with (
        (OUT / f"{mode}.csv").open("w", encoding="utf8", newline="") as f,
        mp.Pool(12, initializer=logging.disable, initargs=(logging.WARNING,)) as pool,
    ):
        writer = csv.writer(f)
        writer.writerow("group record tolerance model tp fn fp flip".split())
        for i, rows in enumerate(pool.imap_unordered(partial(evaluate, mode=mode), jobs), 1):
            writer.writerows(rows)
            if i % 100 == 0:
                print(i, flush=True)
                f.flush()


def summarize(rows, reference, sampled, variants):
    import pandas as pd

    keys = ["group", "record", "tolerance"]
    counts = ["tp", "fn", "fp", "flip"]
    control = reference.set_index(keys, verify_integrity=True)[counts].sort_index()
    models = {"baseline", *variants}
    if set(rows.model) != models:
        raise ValueError("Unexpected models")
    # Include recordings outside the earlier screen as a separate comparison.
    local = {w.name for g, w, _, _ in sampled if g == "manual"}
    public = {g + "/" + w.name for g, w, _, _ in sampled if g != "manual"}
    circor = {w.name for g, w, _, _ in sampled if g == "circor"}
    for name, part in rows.groupby("model"):
        current = part.set_index(keys, verify_integrity=True)[counts].sort_index()
        pd.testing.assert_index_equal(current.index, control.index)
        if name == "baseline":
            pd.testing.assert_frame_equal(current, control)
    rows = rows.copy()
    rows["errors"] = rows.fn + rows.fp
    rows["metric"] = rows.errors.where(rows.group != "circor_phase", rows.flip)
    base = rows[rows.model == "baseline"].set_index(keys).metric
    delta = rows.metric.to_numpy() - base.loc[rows.set_index(keys).index].to_numpy()
    rows["better"] = (delta < 0).astype(int)
    rows["worse"] = (delta > 0).astype(int)
    held = rows[~rows.record.isin(local | public | circor)].copy()
    held["group"] += "_unscreened"
    totals = (
        pd.concat([rows, held])
        .groupby(["group", "tolerance", "model"])[counts + ["errors", "metric", "better", "worse"]]
        .sum()
    )
    return totals


def report(mode):
    import pandas as pd

    rows = pd.read_csv(OUT / f"{mode}.csv")
    previous = pd.read_csv("outputs/sensitivity-benchmark/scores.csv")
    totals = summarize(
        rows,
        previous[previous.model == "simplified"],
        list(sample()),
        {"frames": THRESHOLDS, "scores": VARIANTS, "placement": PLACEMENT, "combined": COMBINED}[mode],
    )
    name = {
        "frames": "frame-threshold",
        "scores": "front-end",
        "placement": "frame-placement",
        "combined": "front-combined",
    }[mode]
    totals.to_csv(f"research/reports/{name}.csv")
    print(totals.metric.unstack().to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--mode", choices=["scores", "frames", "placement", "combined"], default="scores")
    args = parser.parse_args()
    if not args.report_only:
        run(args.mode)
    report(args.mode)
