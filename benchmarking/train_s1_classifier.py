"""Train the native S1 classifier on manual state sequences, holding out whole recordings.

Run from the repository root: python -m benchmarking.train_s1_classifier inputs
Training requires scikit-learn. The engine loads only numeric tree arrays at runtime.
"""

import argparse
import csv
import hashlib
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from pcg.engine.config import DEFAULT_PARAMS
from pcg.engine.run import run_analysis
from pcg.engine.sound_classifier import sound_features
from scripts.migrate_manual_csvs import find_audio


def held_out(paths):
    """Reserve one quarter of each difficulty level, deterministically."""
    reserved = set()
    for group in sorted({p.parent for p in paths}):
        candidates = sorted(
            (p for p in paths if p.parent == group), key=lambda p: hashlib.sha256(p.name.encode()).digest()
        )
        reserved.update(candidates[: max(1, round(len(candidates) / 4))])
    return reserved


def targets(times, spans):
    """Assign each labelled S1 to its closest candidate within the scoring window."""
    y = np.zeros(len(times), dtype=bool)
    if not len(times):
        return y
    for a, b, kind in spans:
        if kind == "S1":
            center = (a + b) / 2
            idx = times.searchsorted(center)
            neighbors = range(max(0, idx - 1), min(len(times), idx + 1))
            nearest = min(neighbors, key=lambda i: abs(times[i] - center))
            if abs(times[nearest] - center) <= 0.1:
                y[nearest] = True
    return y


def annotation_weights(times, sounds):
    """Give extra weight to candidates whose closest annotated sound was marked manually."""
    if not sounds:
        return np.ones(len(times))
    ordered = sorted(sounds, key=lambda sound: sound[0])
    centers = np.array([center for center, _ in ordered])
    manual = np.array([source == "manual" for _, source in ordered])
    right = np.minimum(centers.searchsorted(times), len(centers) - 1)
    left = np.maximum(0, right - 1)
    nearest = np.where(np.abs(times - centers[right]) < np.abs(times - centers[left]), right, left)
    return np.where(manual[nearest], 2.5, 1.0)


def fit_model(features, labels, weights=None):
    model = HistGradientBoostingClassifier(
        max_iter=200,
        max_leaf_nodes=23,
        max_depth=6,
        min_samples_leaf=35,
        learning_rate=0.09,
        l2_regularization=2,
        early_stopping=False,
        random_state=42,
    )
    return model.fit(np.vstack(features), np.concatenate(labels),
                     sample_weight=None if weights is None else np.concatenate(weights))


def export_model(model, path):
    trees = [iteration[0].nodes for iteration in model._predictors]
    width = max(len(tree) for tree in trees)
    arrays = {}
    for key, field in (
        ("feature", "feature_idx"),
        ("threshold", "num_threshold"),
        ("left", "left"),
        ("right", "right"),
        ("value", "value"),
        ("missing_left", "missing_go_to_left"),
    ):
        dtype = float if key in ("value", "threshold") else np.int32
        table = np.zeros((len(trees), width), dtype=dtype)
        for i, tree in enumerate(trees):
            table[i, : len(tree)] = tree[field]
            if key == "feature":
                table[i, : len(tree)][tree["is_leaf"].astype(bool)] = -1
        arrays[key] = table
    np.savez_compressed(path, **arrays, bias=model._baseline_prediction.item(), depth=model.max_depth)


def recording_rows(task):
    """Feature rows, targets and weights for one annotated recording (None if too short)."""
    path, frame_probs = task
    wav = find_audio(path)
    if wav is None:
        raise ValueError(f"Missing recording for {path}")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
        spans = [(float(r["start_sec"]), float(r["end_sec"]), r["state"]) for r in rows]
        sounds = [((a + b) / 2, row.get("source")) for (a, b, state), row in zip(spans, rows)
                  if state in ("S1", "S2")]
    first = []

    def collect(stage, payload):
        if stage == "pass2":
            first.extend(payload["s1_peaks"])

    result = run_analysis(
        str(wav), dict(DEFAULT_PARAMS, enable_s1_classifier=False), compute_pass2_metrics=True, on_stage=collect
    )
    raw = np.unique(result.all_raw_peaks)
    if len(raw) < 4:
        return None
    times = raw / result.sample_rate
    x = sound_features(raw, result.algorithm_envelope, result.sample_rate, first, frame_probs)
    valid = (times >= min(s[0] for s in spans)) & (times <= max(s[1] for s in spans))
    for a, b, kind in spans:
        if kind == "noisy":
            valid &= ~((times >= a) & (times < b))
    return x[valid], targets(times, spans)[valid], annotation_weights(times[valid], sounds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, default=Path("pcg/engine/s1_classifier.npz"))
    parser.add_argument("--frame-oof", type=Path, default=None,
                        help="out-of-fold frame probabilities from train_frame_model (outputs/frame_model/oof.npz); "
                             "without it the frame-model features are left missing")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    paths = sorted(args.root.rglob("*_manual_state_se*.csv"))
    reserved = held_out(paths)
    frame_oof = {}
    if args.frame_oof is not None:
        with np.load(args.frame_oof) as data:
            frame_oof = {str(name): data[f"p{i}"] for i, name in enumerate(data["names"])}
    tasks = []
    for path in paths:
        if path in reserved:
            continue
        if args.frame_oof is not None and str(path) not in frame_oof:
            raise ValueError(f"No out-of-fold frame probabilities for {path}")
        tasks.append((path, frame_oof.get(str(path))))
    # Each recording runs the engine independently (with the classifier off, so the
    # result does not depend on any model); run them in parallel.
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = [r for r in pool.map(recording_rows, tasks) if r is not None]
    features, labels, weights = (list(part) for part in zip(*rows))
    export_model(fit_model(features, labels, weights), args.output)


if __name__ == "__main__":
    main()
