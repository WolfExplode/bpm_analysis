"""Paired ablations. Run cache_s1_study first. Training overlap is documented in docs/benchmarks/s1-ablation.md."""

import argparse
from functools import lru_cache
import json
import logging
import multiprocessing as mp
import random
from contextlib import ExitStack
from unittest.mock import patch

from .cache_s1_study import CACHE, DEFAULT_PARAMS, run
from .local_s1 import MODELS, adaptive_features
from .fit_ablation import unified_features, context_features
from pcg.engine import sound_classifier as sc, frame_model as fm, correction
import numpy as np

VARIANTS = (
    "baseline no_prior anchors raw no_pairs no_frame no_extra no_boost no_templates "
    "no_timing no_adapt no_phase no_decode no_repair no_guard no_adjust "
    "fixed_mix phase_only trees_only raw_phase raw_adjust anchors_adjust"
).split()


MODEL_VARIANTS = (
    "unified naive_unified independent unified_adjust independent_adjust context independent_context"
).split()
LOCAL = [key + suffix for key in MODELS for suffix in ("", "_pair")]
MODEL_VARIANTS += LOCAL
OTHER_VARIANTS = "naive_simple linear linear_simple contrast contrast_simple vote_simple".split()


@lru_cache(maxsize=4)
def study_model(name):
    with np.load(CACHE / (name + ".npz")) as data:
        return dict(data)


def counts(ref, pred, second, windows, manual, tol, *, regions=None):
    # Native manual scoring matches before excluding unlabelled extras. Public
    # datasets clip predictions to labelled windows before matching.
    def inside(a):
        if not len(windows):
            return np.ones(len(a), dtype=bool)
        i = windows[:, 0].searchsorted(a, side="right") - 1
        return (i >= 0) & (a <= windows[i, 1])

    if not manual:
        pred, second = pred[inside(pred)], second[inside(second)]
    used = np.zeros(len(pred), bool)
    matched = np.zeros(len(ref), bool)
    lo = pred.searchsorted(ref - tol - 1e-10)
    hi = pred.searchsorted(ref + tol + 1e-10, side="right")
    for i in range(len(ref)):
        best = None
        distance = float("inf")
        for j in range(lo[i], hi[i]):
            delta = abs(pred[j] - ref[i])
            if not used[j] and delta <= tol and (delta < distance or (not manual and delta == distance)):
                best, distance = j, delta
        if best is not None:
            used[best] = matched[i] = True
    extras = ~used & inside(pred)
    if regions is not None:
        # Restrict after one-to-one matching to avoid artificial boundary errors.
        def included(times):
            selected = np.zeros(len(times), dtype=bool)
            for a, b in regions:
                selected |= (times >= a) & (times <= b)
            return selected

        keep = included(ref)
        ref, matched = ref[keep], matched[keep]
        extras &= included(pred)
    misses = ref[~matched]
    flips = 0
    if len(second):
        j = second.searchsorted(misses)
        distance = np.minimum(abs(second[j - 1] - misses), abs(second[np.minimum(j, len(second) - 1)] - misses))
        flips = np.count_nonzero(distance <= tol)
    return [int(matched.sum()), len(misses), int(extras.sum()), int(flips)]


def variants(path, names):
    with np.load(path, allow_pickle=False) as data:
        d = dict(data)
    sr, env, raw = int(d["sr"]), d["env"], d["raw"]
    params = dict(DEFAULT_PARAMS, pass3_calculate_large_gaps=False)
    noise = [dict(start=a, end=b) for a, b in d["noise"]]
    results, timelines, scores, phase = {}, {}, {}, {}
    for name in names:
        first, pairs = d["first"], d["pairs"].tolist()
        if name in ("no_prior", "naive_unified", "naive_simple"):
            first, pairs = d["naive"], d["naive_pairs"].tolist()
        if name.startswith("anchors"):
            first, pairs = d["anchor"], d["anchor_pairs"].tolist()
        if name.startswith(("raw", "independent")) or (name in LOCAL and not name.endswith("_pair")):
            first, pairs = raw[:0], []
        probs, spec = d["probs"], d["spec"]
        if name == "no_frame":
            probs = spec = None
        threshold = 1 if name == "no_extra" else params["s1_frame_candidate_threshold"]
        boost = params["s1_frame_evidence_weight"]
        if name in (
            "no_boost",
            "no_adjust",
            "raw_adjust",
            "anchors_adjust",
            "trees_only",
            "phase_only",
            "raw_phase",
        ):
            boost = 0

        single = name in MODEL_VARIANTS
        direct = name.split("_")[0] in ("contrast", "linear", "vote")
        if direct or (single and not name.endswith("_adjust")):
            boost = 0

        def classify(peaks, env, sr, seeds, probabilities):
            if single:
                model_name = "independent" if name.startswith("independent") else "unified"
                if name.endswith("context") or name in LOCAL:
                    model_name = name
                key = (model_name, seeds.tobytes())
                if key not in scores:
                    fn = context_features if name.endswith("context") else unified_features
                    if name in LOCAL:
                        # Preserve old pairs only for the downstream timeline in _pair.
                        fn = adaptive_features
                        model_name = name.removesuffix("_pair")
                    features = fn(peaks, env, sr, seeds, probabilities, spec)
                    scores[key] = sc._tree_scores(features, study_model(model_name))
                return scores[key]
            key = (peaks.tobytes(), seeds.tobytes(), probabilities is None)
            if key not in scores:
                scores[key] = original(peaks, env, sr, seeds, probabilities)
            if direct:
                p = fm.peak_features(peaks / sr, probabilities)
                delta = {
                    "contrast": p[:, 0] - p[:, 1],
                    "linear": 2 * p[:, 0] - 1,
                    "vote": np.sign(p[:, 0] - 0.5),
                }[name.split("_")[0]]
                return scores[key] + delta
            return scores[key]

        def combine(times, features, probabilities, original_scores):
            if single or name in ("no_phase", "trees_only"):
                return original_scores
            weight = np.clip((11 - np.mean(np.abs(original_scores))) / 5, 0, 0.75)
            if name == "fixed_mix":
                weight = 0.5
            if name in ("phase_only", "raw_phase"):
                weight = 1
            if weight == 0:
                return original_scores
            key = times.tobytes()
            if key not in phase:
                x = sc.phase_features(times, features, probabilities)
                phase[key] = sc._tree_scores(x, sc._model("phase_model.npz"))
            return original_scores + weight * (phase[key] - original_scores)

        original = sc.classify_sounds
        with ExitStack() as stack:
            stack.enter_context(patch.object(sc, "classify_sounds", classify))
            stack.enter_context(patch.object(sc, "_combine_phase_scores", combine))
            if (single and not name.endswith("_adjust")) or name in (
                "no_adapt",
                "no_adjust",
                "raw_adjust",
                "anchors_adjust",
                "trees_only",
                "phase_only",
                "raw_phase",
            ):
                stack.enter_context(patch.object(sc, "recording_evidence", lambda *args: 0.0))
            if name in ("no_timing", "naive_simple") or name.endswith("_simple"):
                stack.enter_context(patch.object(fm, "_s2_support", lambda *args: 0.0))
            if name == "no_templates":
                stack.enter_context(patch.object(sc, "recording_evidence", timing_only))
            if name == "no_decode":
                stack.enter_context(patch.object(sc, "_decode_cycles", lambda t, s: s > -1))
            refined = sc.refine_s1_candidates(
                raw, env, sr, first, pairs, probs, threshold, boost, params["s1_frame_evidence_clip"], spec
            )
        if refined is not None:
            first, pairs = refined[:2]
        if name == "no_pairs":
            pairs = []
        repair = name != "no_repair"
        key = (
            tuple(first),
            tuple(map(tuple, pairs)),
            refined is not None,
            repair and bool(noise),
            name == "no_guard" and bool(noise),
        )
        if key not in timelines:
            data = dict(s1_s2_pairs=pairs, noise_event_segments=noise, s1_classifier_applied=refined is not None)
            with ExitStack() as stack:
                if name == "no_guard":
                    stack.enter_context(patch.object(correction, "_frequent_s1_noise_overlap", lambda *args: False))
                run.run_pass3_correction(first, raw, data, env, sr, dict(params, pass3_enable_noise_repair=repair))
            boundaries = data.get("pass3_state_boundaries", [])
            pred, second = [
                np.array(sorted((a / sr + b / sr) / 2 for a, b, s, _ in boundaries if s == kind))
                for kind in ("S1", "S2")
            ]
            timelines[key] = [
                counts(d["labels"], pred, second, d["windows"], path.parent.name == "manual", tol)
                for tol in (0.1, 0.06)
            ]
        results[name] = timelines[key]
    return [path.parent.name, path.stem, results]


def timing_only(times, features, probabilities):
    first = fm.find_peaks(probabilities[:, 1], height=0.8, distance=20)[0]
    second = fm.find_peaks(probabilities[:, 2], height=0.7, distance=20)[0]
    if min(len(first), len(second)) < 5:
        return 0.0
    frames = np.clip(np.rint(times * fm.FRAME_RATE).astype(int), 0, len(features) - 1)
    return fm._s2_support(frames, first, second, probabilities)


def paths(screen):
    for folder in sorted(CACHE.iterdir()):
        if not folder.is_dir() or folder.name == "fit":
            continue
        files = sorted(folder.glob("*.npz"))
        if screen and folder.name not in ("training-f", "manual", "set_a", "set_b"):
            random.Random(43).shuffle(files)
            files = files[: 180 if folder.name == "circor" else 70]
        yield from files


def worker(job):
    return variants(*job)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--screen", action="store_true")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS + MODEL_VARIANTS + OTHER_VARIANTS, default=VARIANTS)
    parser.add_argument("--groups", nargs="+")
    args = parser.parse_args()
    jobs = [(p, args.variants) for p in paths(args.screen) if not args.groups or p.parent.name in args.groups]
    if not jobs:
        parser.error("No matching cache files. Run python -m benchmarking.cache_s1_study first.")
    with mp.Pool(args.workers, initializer=logging.disable, initargs=(logging.WARNING,)) as pool:
        with open(args.output, "w", encoding="utf8") as f:
            for row in pool.imap_unordered(worker, jobs):
                print(json.dumps(row), file=f, flush=True)
