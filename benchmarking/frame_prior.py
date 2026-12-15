"""S1 experiment without heuristic passes 1 and 2 using the shared envelope candidates and frame CNN.

Run python -m benchmarking.frame_prior outputs/frame_prior.jsonl after cache_s1_study.
Use --audio to recompute the detector inputs from recordings. Manual labels are read live.
"""
import argparse
import json
import logging
import multiprocessing as mp
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter, maximum_filter1d
from scipy.signal import correlate

from pcg.engine import frame_model as fm, sound_classifier as sc
from pcg.engine.classifier import envelope_candidates
from .ablate_s1 import counts, paths, study_model
from .fit_ablation import context_features
from .cache_s1_study import DEFAULT_PARAMS, circor, manual, run, recordings


def local_period(probs):
    """Local S1 autocorrelation, evaluated once per second over eight seconds."""
    rate = fm.FRAME_RATE
    times = np.arange(0, len(probs), rate)
    periods = []
    for t in times:
        x = probs[max(0, t - 4 * rate):t + 4 * rate, 1].astype(float)
        # Subtracting the mean of a constant float can leave a tiny periodic residual.
        if np.ptp(x) == 0:
            periods.append(0)
            continue
        x -= x.mean()
        ac = correlate(x, x, mode="full")[len(x) - 1:]
        lo, hi = round(0.25 * rate), round(1.6 * rate)
        if len(ac) <= lo or ac[0] == 0:
            periods.append(0)
            continue
        peak = lo + int(ac[lo:hi].argmax())
        periods.append(peak if ac[peak] > 0.15 * ac[0] else 0)
    return times, median_filter(periods, size=3, mode="nearest")


def frame_seeds(peaks, sr, probs):
    """Use the probability at a candidate and at the two projected adjacent beats."""
    frames = np.clip(np.rint(peaks * (fm.FRAME_RATE / sr)).astype(int), 0, len(probs) - 1)
    times, periods = local_period(probs)
    rr = np.rint(np.interp(frames, times, periods)).astype(int)
    p = maximum_filter1d(probs[:, 1], 9, mode="nearest")
    second = maximum_filter1d(probs[:, 2], 9, mode="nearest")

    def adjacent(values):
        positions = frames[:, None] + rr[:, None] * np.array([-1, 1])
        valid = (rr[:, None] > 0) & (positions >= 0) & (positions < len(values))
        return np.where(valid, values[positions.clip(0, len(values) - 1)], 0.0).mean(axis=1, dtype=float)

    return p[frames], adjacent(p), adjacent(second)


def frame_pairs(first, raw, sr, probs, *, after=0.065, before=0.0):
    """Associate the strongest frame-supported S2 in each decoded cycle."""
    s2 = fm.peak_features(raw / sr, probs)[:, 1]
    left = raw.searchsorted(first + after * sr)
    right = raw.searchsorted(np.minimum(first + 0.45 * sr, np.r_[first[1:] - before * sr, np.inf]))
    pairs = []
    for start, a, b in zip(first, left, right):
        if b > a:
            i = a + s2[a:b].argmax()
            if s2[i] >= 0.5:
                pairs.append((int(start), int(raw[i])))
    return pairs


def references(ref):
    spans = manual._load_annotation_states(ref)
    slack = manual.UNSCORED_SLACK_SEC
    windows = circor.labeled_windows([(a - slack, b + slack, k) for a, b, k in spans if k != "noisy"])
    return np.asarray(circor.s1_centers(spans)), np.asarray(windows)


VARIANTS = ("raw", "frame", "periodic", "raw_boost", "raw_center", "context", "context_blend", "combined_contrast")


def detect(raw, env, sr, probs, spec, variants):
    """Yield S1s and observed S2s without access to any heuristic labels or pairs."""
    if probs is None or not len(probs):
        raise ValueError("The experiment requires the frame model")
    threshold = DEFAULT_PARAMS["s1_frame_candidate_threshold"]
    peaks = np.union1d(raw, sc.frame_candidates(raw, env, sr, probs, threshold))
    times = peaks / sr
    p, support, opposition = frame_seeds(peaks, sr, probs)
    native = context = None
    for name in variants:
        if name not in VARIANTS:
            raise ValueError(name)
        if name in ("raw", "frame", "periodic"):
            mask = {"raw": np.zeros(len(p), bool), "frame": p >= 0.5, "periodic": p + 0.5 * support >= 0.6}[name]
            seeds = peaks[mask]
            refined = sc.refine_s1_candidates(
                raw, env, sr, seeds, [], probs, threshold, DEFAULT_PARAMS["s1_frame_evidence_weight"],
                DEFAULT_PARAMS["s1_frame_evidence_clip"], spec,
            )
            first = seeds if refined is None else refined[0]
        elif len(peaks) < 4:
            first = peaks[p >= 0.5]
        else:
            if name not in ("raw_boost", "raw_center") and context is None:
                features = context_features(peaks, env, sr, peaks[:0], probs, spec)
                context = sc._tree_scores(features, study_model("independent_context"))
            if name != "context" and native is None:
                base = sc.classify_sounds(peaks, env, sr, peaks[:0], probs)
                prob = np.clip(fm.peak_features(times, probs)[:, 0], 1e-3, 1 - 1e-3)
                limit = DEFAULT_PARAMS["s1_frame_evidence_clip"]
                base += DEFAULT_PARAMS["s1_frame_evidence_weight"] * np.clip(np.log(prob / (1 - prob)), -limit, limit)
                base += fm.recording_evidence(times, spec, probs)
                native = sc._combine_phase_scores(times, spec, probs, base)
            if name == "raw_boost":
                scores = native + support
            elif name == "raw_center":
                scores = native + 2 * support - 0.5
            elif name == "context":
                scores = context
            else:
                scores = (native + context) / 2
                if name == "combined_contrast":
                    scores = scores + support - opposition
            first = peaks[sc._decode_cycles(times, scores)]
        yield name, first, frame_pairs(first, raw, sr, probs)


def evaluate(job, detector=detect, region_selector=None):
    path, ref, wav, variants = job
    group = path.parent.name
    params = dict(DEFAULT_PARAMS, pass3_calculate_large_gaps=False)
    with np.load(path) as src:
        labels, windows = references(ref) if ref else (src["labels"], src["windows"])
        if wav is None:
            raw, env, sr = src["raw"], src["env"], int(src["sr"])
            probs, spec = src["probs"], src["spec"]
            noise = [dict(start=a, end=b) for a, b in src["noise"]]
            initial, pairs = src["first"], src["pairs"].tolist()
        else:
            band, sr, floor, _, inverse, clean, audio = run.preprocess_audio(str(wav), params, None)
            env = band if clean is None else clean
            raw = envelope_candidates(env, sr, params, floor.values)
            if not np.array_equal(raw, src["raw"]):
                raise ValueError(f"Envelope candidates changed for {wav}")
            probs, spec = fm.analyse_frames(audio, sr)
            noise = run.compute_noise_event_segments(inverse, sr, params) if inverse is not None else []

    regions = region_selector(labels, windows) if region_selector else None

    def score(data):
        states = data.get("pass3_state_boundaries", [])
        pred, second = [
            np.array(sorted((a / sr + b / sr) / 2 for a, b, s, _ in states if s == kind)) for kind in ("S1", "S2")
        ]
        return [counts(labels, pred, second, windows, bool(ref), tol, regions=regions) for tol in (0.1, 0.06)]

    def timeline(first, pairs, learned=True):
        data = dict(s1_s2_pairs=pairs, noise_event_segments=noise, s1_classifier_applied=learned)
        run.run_pass3_correction(first, raw, data, env, sr, params)
        return score(data)

    if wav is not None:
        hint = manual._extract_start_bpm(wav.name) if ref else None
        baseline = score(run.run_analysis(str(wav), DEFAULT_PARAMS.copy(), hint).analysis_data)
    else:
        refined = sc.refine_s1_candidates(
            raw, env, sr, initial, pairs, probs, params["s1_frame_candidate_threshold"],
            params["s1_frame_evidence_weight"], params["s1_frame_evidence_clip"], spec,
        )
        baseline = timeline(*refined[:2]) if refined is not None else timeline(initial, pairs, False)

    results = {"baseline": baseline}
    for name, first, pairs in detector(raw, env, sr, probs, spec, variants):
        results[name] = timeline(first, pairs)
    return group, path.stem, results


def benchmark(variants, detector, description, region_selector=None, *, irregular_selector=None):
    from functools import partial

    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("output")
    parser.add_argument("--variants", nargs="+", choices=variants, default=variants)
    parser.add_argument("--groups", nargs="+")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--audio", action="store_true")
    regions = parser.add_mutually_exclusive_group()
    if region_selector:
        regions.add_argument("--transitions", action="store_const", dest="region", const=region_selector,
                             help="Only score manual tempo change windows")
    if irregular_selector:
        regions.add_argument("--irregular", action="store_const", dest="region", const=irregular_selector,
                             help="Only score manual irregular intervals")
    args = parser.parse_args()
    region_selector = getattr(args, "region", None)
    if region_selector:
        args.groups = ["manual"]
    refs = {Path(wav).name: ann for _, wav, ann in manual._collect_labeled_wav_files("inputs")}
    audio = {(g, w.name): w for g, w, _ in recordings() if g != "fit"} if args.audio else {}
    jobs = []
    for path in paths(False):
        group = path.parent.name
        if not args.groups or group in args.groups:
            ref = refs[path.stem] if group == "manual" else None
            wav = audio[group, path.stem] if args.audio else None
            jobs.append((path, ref, wav, args.variants))
    if not jobs:
        parser.error("No evaluation files. Run benchmarking.cache_s1_study first.")
    jobs.sort(key=lambda job: (job[0].parent.name != "manual", -job[0].stat().st_size))
    with mp.Pool(args.workers, initializer=logging.disable, initargs=(logging.WARNING,)) as pool:
        with open(args.output, "w", encoding="utf8") as out:
            worker = partial(evaluate, detector=detector, region_selector=region_selector)
            for row in pool.imap_unordered(worker, jobs):
                print(json.dumps(row), file=out, flush=True)


if __name__ == "__main__":
    benchmark(VARIANTS, detect, __doc__)
