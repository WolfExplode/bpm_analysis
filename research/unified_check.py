"""Compare one S1 ensemble with production on matched candidates and labels."""

import argparse
import logging
import multiprocessing as mp
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

from . import noise_study as ns
from .fit_ablation import context_model, manual_training
from .local_s1_groups import irregular_windows, transition_windows
from .short_cycles import short_cost
from .transition import center
from .noise_study import fp

OUT = Path("outputs/unified_check")
# Training cache layout: level, six neighbour triples, envelope shape,
# frame evidence and four-band acoustic context. No heuristic seed columns.
COLUMNS = np.r_[0, 2:20, 26:32, 83:90, 170:182]
MODELS = ("low", "single", "compact")


def fit(fold):
    from training.train_s1_classifier import export_model

    with np.load(ns.OUT / "original.npz") as d:
        x, y = [d["x"][:, COLUMNS]], [d["y"]]
    split = ns.folds(sorted(ns.rows()))
    for name in sorted(split):
        if split[name] == fold:
            continue
        with np.load(ns.OUT / (name + ".npz")) as d:
            keep = d["valid"] & d["exercise"]
            x.append(d["x"][keep][:, COLUMNS])
            y.append(d["y"][keep])
    weights = np.ones(sum(map(len, y)))
    weights[len(y[0]) :] = 0.01
    model = context_model()
    model.fit(np.vstack(x), np.concatenate(y), sample_weight=weights)
    export_model(model, OUT / f"compact_{fold}.npz")
    return fold, len(weights)


def train(workers):
    OUT.mkdir(parents=True, exist_ok=True)
    with mp.Pool(workers) as pool:
        for result in pool.imap_unordered(fit, range(-1, 5)):
            print(result, flush=True)


def compact_features(peaks, env, sr, probs, spec):
    """Compute only the 44 inputs used by the compact ensemble."""
    times = peaks / float(sr)
    amp = env[peaks]
    floor = max(float(amp.max()) * 1e-8, np.finfo(float).tiny)
    level = np.log((amp + floor) / (median_filter(amp, size=15, mode="nearest") + floor))
    parts = [level]
    for offset in (-3, -2, -1, 1, 2, 3):
        other = np.clip(np.arange(len(peaks)) + offset, 0, len(peaks) - 1)
        gap = np.abs(times - times[other])
        ratio = np.log((amp + floor) / (amp[other] + floor))
        parts.extend((gap, ratio, median_filter(gap, size=13, mode="nearest")))
    for seconds in (-0.06, -0.03, -0.015, 0.015, 0.03, 0.06):
        pos = np.clip(peaks + round(seconds * sr), 0, len(env) - 1)
        parts.append(np.log((env[pos] + floor) / (amp + floor)))
    parts.extend((fp.fm.peak_features(times, probs), ns.acoustic_context(peaks, sr, spec)))
    return np.column_stack(parts).astype(np.float32)


@lru_cache(None)
def model(name, fold):
    folder = OUT if name == "compact" else ns.OUT
    with np.load(folder / f"{name}_{fold}.npz") as z:
        return dict(z)


def decode(peaks, raw, sr, probs, scores):
    chosen = fp.sc._decode_cycles(peaks / sr, scores, interval_cost=short_cost)
    first = center(peaks[chosen], raw, sr)
    return first, fp.frame_pairs(first, raw, sr, probs, after=0.10, before=0.08)


def detect(raw, env, sr, probs, spec, variants=MODELS):
    extra = fp.sc.frame_candidates(raw, env, sr, probs, fp.DEFAULT_PARAMS["s1_frame_candidate_threshold"])
    peaks = np.union1d(raw, extra)
    if not len(peaks):
        for name in variants:
            yield name, peaks, []
        return
    if "compact" in variants:
        compact = compact_features(peaks, env, sr, probs, spec)
        scores = fp.sc._tree_scores(compact, model("compact", -1))
        yield "compact", *decode(peaks, raw, sr, probs, scores)
    if "low" in variants or "single" in variants:
        x = ns.features(peaks, env, sr, probs, spec).astype(np.float32)
        if "compact" in variants:
            np.testing.assert_array_equal(compact, x[:, COLUMNS])
        scores = fp.sc._tree_scores(x, model("low", -1))
        if "single" in variants:
            yield "single", *decode(peaks, raw, sr, probs, scores)
        if "low" in variants:
            _, support, _ = fp.frame_seeds(peaks, sr, probs)
            first, second = ns.directional_prior(peaks / sr, probs)
            yield "low", *decode(peaks, raw, sr, probs, scores + (first - second + support))


def public(path, detector=detect, variants=MODELS):
    group, name, results = fp.evaluate((path, None, None, variants), detector=detector)
    groups = ["public", "physionet" if group.startswith("training") else group]
    if group == "training-f":
        groups.append("group_f")
    return [
        (g, group + "/" + name, tol, m, *values)
        for g in groups
        for m, rows in results.items()
        for tol, values in zip((100, 60), rows, strict=True)
    ]


def evaluate(stage, workers, *, output=OUT, worker=None, extra_columns=()):
    import csv

    if stage == "public":
        jobs = [p for p in fp.paths(False) if p.parent.name != "manual"]
        worker = worker or public
    elif stage == "manual":
        fitted = {p.stem for p in manual_training()}
        jobs = [(Path(w), ref, Path(w).name in fitted) for _, w, ref in fp.manual._collect_labeled_wav_files("inputs")]
        worker = worker or manual
    else:
        jobs = sessions()
        worker = worker or auricle
    with (
        mp.Pool(workers, initializer=logging.disable, initargs=(logging.WARNING,)) as pool,
        (output / (stage + ".csv")).open("w", newline="", encoding="utf8") as f,
    ):
        writer = csv.writer(f)
        writer.writerow("group record tolerance model tp fn fp flip".split() + list(extra_columns))
        for i, rows in enumerate(pool.imap_unordered(worker, jobs), 1):
            writer.writerows(rows)
            if i % (250 if stage == "public" else 20) == 0:
                print(stage, i, flush=True)
                f.flush()
        print(stage, len(jobs), flush=True)


def sounds(data, sr):
    return tuple(
        np.asarray([(a / sr + b / sr) / 2 for a, b, k, _ in data["pass3_state_boundaries"] if k == kind])
        for kind in ("S1", "S2")
    )


def timeline(first, pairs, raw, env, sr, noise):
    data = dict(s1_s2_pairs=pairs, noise_event_segments=noise, s1_classifier_applied=True)
    fp.run.run_pass3_correction(first, raw, data, env, sr, dict(fp.DEFAULT_PARAMS, pass3_calculate_large_gaps=False))
    return sounds(data, sr)


def manual_inputs(wav, *, include_first=False):
    from unittest.mock import patch

    inputs = {}

    def capture(raw, env, sr, first, data, **kwargs):
        if include_first:
            inputs["first"] = np.asarray(first).copy()
        inputs.update(raw=raw, env=env, sr=sr, probs=kwargs["frame_probs"], spec=kwargs["frame_spectra"])
        return fp.sc.apply_s1_classifier(raw, env, sr, first, data, **kwargs)

    with patch.object(fp.run, "apply_s1_classifier", capture):
        result = fp.run.run_analysis(str(wav), dict(fp.DEFAULT_PARAMS), fp.manual._extract_start_bpm(wav.name))
    if not result.ok:
        raise ValueError(wav)
    return result, inputs


def manual(job, detector=detect, phase_counts=None, *, s1_only=False):
    result, inputs = manual_inputs(job[0])
    pred = {"baseline": sounds(result.analysis_data, result.sample_rate)}
    noise = result.analysis_data.get("noise_event_segments", [])
    for name, first, pairs in detector(**inputs):
        pred[name] = timeline(first, pairs, inputs["raw"], inputs["env"], inputs["sr"], noise)
    return manual_counts(job, pred, phase_counts, s1_only=s1_only)


def manual_counts(job, pred, phase_counts=None, *, s1_only=False):
    wav, ref, fitted = job
    refs, windows = fp.references(ref)
    if not s1_only:
        s2 = np.asarray(fp.circor.s2_centers(fp.manual._load_annotation_states(ref)))
    groups = {"manual": None}
    if not fitted:
        groups.update(outside=None, irregular=irregular_windows(refs, windows), tempo=transition_windows(refs, windows))
    rows = []
    for name, (first, second) in pred.items():
        for tol in (100, 60):
            if not s1_only and phase_counts is not None and not fitted:
                rows.append(("phase", wav.name, tol, name, *phase_counts(refs, s2, first, second, tol / 1000)))
            for group, regions in groups.items():
                counts = fp.counts(refs, first, second, windows, True, tol / 1000, regions=regions)
                rows.append((group, wav.name, tol, name, *counts))
            if s1_only:
                continue
            counts = fp.counts(s2, second, first, windows, True, tol / 1000)
            rows.append(("manual_s2", wav.name, tol, name, *counts))
            if not fitted:
                rows.append(("outside_s2", wav.name, tol, name, *counts))
    return rows


def sessions():
    import json

    rows = ns.rows()
    split = ns.folds(sorted(rows))
    with open("outputs/aur_compare.jsonl") as f:
        saved = {r["record"]: r["production"] for r in map(json.loads, f)}
    if rows.keys() != saved.keys():
        raise ValueError("Production sessions differ from evaluation sessions")
    return [(row, split[name], saved[name]) for name, row in rows.items()]


def original_scores(d, fold):
    base = fp.sc._tree_scores(d["x"], model("low", fold))
    compact = fp.sc._tree_scores(d["x"][:, COLUMNS], model("compact", fold))
    return (("compact", compact), ("single", base), ("low", base + d["prior"]))


def auricle(job, scorer=original_scores):
    from .auricle_summary import event_counts

    row, fold, baseline = job
    name = row["record"]
    refs, masks, _, live, _ = ns.reference_masks(row, ns.LAG)
    with np.load(ns.OUT / (name + ".npz")) as z:
        d = dict(z)
    sr = int(d["sr"])
    noise = [dict(start=a, end=b) for a, b in d["noise"]]
    predictions = {"baseline": baseline}
    for key, scores in scorer(d, fold):
        first, pairs = decode(d["peaks"], d["raw"], sr, d["probs"], scores)
        predictions[key] = timeline(first, pairs, d["raw"], d["env"], sr, noise)
    results = []
    for key, pred in predictions.items():
        for tol in (100, 60):
            events = event_counts(refs, *pred, tol / 1000)
            for group in ("all", "rest", "exercise", "onset", "recovery", "exercise_tempo"):
                counts = []
                for times in events.values():
                    t = times[(times >= 0) & (times < len(live))]
                    counts.append(int((masks[group][t] & live[t]).sum()))
                results.append(("auricle_" + group, name, tol, key, *counts))
    return results


def paired_results(output, models):
    import pandas as pd

    scores = pd.concat([pd.read_csv(output / (stage + ".csv")) for stage in ("manual", "public", "auricle")])
    expected = {
        "manual": {Path(w).name for _, w, _ in fp.manual._collect_labeled_wav_files("inputs")},
        "public": {p.parent.name + "/" + p.stem for p in fp.paths(False) if p.parent.name != "manual"},
        "auricle_all": set(ns.rows()),
    }
    for group, records in expected.items():
        for tol in (60, 100):
            subset = scores[(scores.group == group) & (scores.tolerance == tol)]
            if set(subset.record) != records:
                raise ValueError(f"Incomplete {group} results at {tol} ms")
    scores["references"] = scores.tp + scores.fn
    scores["errors"] = scores.fn + scores.fp
    keys = ["group", "tolerance", "record"]
    paired = scores.groupby(keys)
    if set(scores.model) != {"baseline", *models} or not (
        paired.model.nunique().eq(len(models) + 1).all()
        and paired.size().eq(len(models) + 1).all()
        and paired.references.nunique().eq(1).all()
    ):
        raise ValueError("Expected one matched result per model")
    baseline = scores[scores.model == "baseline"].set_index(keys).errors
    scores["delta"] = scores.errors - baseline.reindex(pd.MultiIndex.from_frame(scores[keys])).to_numpy()
    scores["improved"] = scores.delta < 0
    scores["worse"] = scores.delta > 0
    totals = scores.groupby(["group", "tolerance", "model"])[
        ["references", "tp", "fn", "fp", "flip", "errors", "delta", "improved", "worse"]
    ].sum()
    totals["f1_percent"] = 200 * totals.tp / (2 * totals.tp + totals.errors)
    return scores, totals


def summarize():
    scores, totals = paired_results(OUT, MODELS)
    totals.to_csv("research/reports/unified-check.csv", float_format="%.5f")
    for group in ("manual", "outside", "outside_s2", "auricle_exercise"):
        part = scores[(scores.group == group) & (scores.tolerance == 100)]
        units = part.record.str.rsplit("_", n=1).str[0] if group.startswith("auricle") else part.record
        table = part.groupby(["model", units])[["tp", "fn", "fp"]].sum()
        n = len(table.loc["baseline"])
        sample = np.random.default_rng(42).integers(n, size=(10000, n))

        def f1(key):
            tp, fn, extras = table.loc[key].to_numpy()[sample].sum(axis=1).T
            return 200 * tp / np.maximum(1, 2 * tp + fn + extras)

        print(group, "low minus baseline F1, 95% interval", np.percentile(f1("low") - f1("baseline"), [2.5, 97.5]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "manual", "public", "auricle", "report"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.stage == "train":
        train(args.workers)
    elif args.stage == "report":
        summarize()
    else:
        evaluate(args.stage, args.workers)
