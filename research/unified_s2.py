"""Compare learned S2 ranking and direct delay prediction at fixed decoded S1s."""

import argparse
import logging
import multiprocessing as mp
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

from . import unified_phase as phase
from .fit_ablation import CACHE, training_candidates
from .noise_study import fp
from .unified_check import ns
from . import unified_check as uc

OUT = Path("outputs/unified_s2")
LAGS = round(0.6 * fp.fm.FRAME_RATE)


def traces(first, sr, probs):
    """S2 probability by lag from S1 and the same trace pooled across nearby cycles."""
    lag = np.arange(LAGS)
    index = np.rint(first * (fp.fm.FRAME_RATE / sr)).astype(int)[:, None] + lag
    trace = np.r_[probs[:, 2], 0][np.minimum(index, len(probs))]
    return np.column_stack((trace, median_filter(trace, size=(9, 1), mode="nearest")))


def cycle_features(first, sr, probs, env):
    """Add RR and the amplitude profile relative to the strongest sample in the cycle view."""
    trace = traces(first, sr, probs)[:-1]
    lag = np.arange(LAGS)
    index = first[:-1, None] + np.rint(lag * sr / fp.fm.FRAME_RATE).astype(int)
    amp = np.r_[env, 0][np.minimum(index, len(env))]
    scale = amp.max(axis=1, keepdims=True)
    return np.column_stack((trace, np.diff(first) / sr, amp / np.where(scale > 0, scale, 1)))


def targets(first, second, windows):
    """Use only complete, continuously labeled cycles containing exactly one S2."""
    i = second.searchsorted(first)
    keep = np.zeros(max(len(first) - 1, 0), bool)
    for a, b in windows:
        keep |= (first[:-1] >= a) & (first[1:] <= b)
    j = np.flatnonzero(keep & (np.diff(i) == 1))
    return j, second[i[j]] - first[j]


def extract(job):
    path, q, annotation = job
    manual = q is not None
    spans = fp.manual._load_annotation_states(annotation) if manual else fp.circor.load_tsv(annotation)
    second = np.asarray(fp.circor.s2_centers(spans))
    d, peaks, probs, valid, y = training_candidates(path, q, fp.references(annotation) if manual else None)
    sr = int(d["sr"])
    first = uc.center(peaks[valid & (y == 1)], d["raw"], sr)
    j, delay = targets(first / sr, second, d["windows"])
    return cycle_features(first, sr, probs, d["env"])[j], delay


def fit_regressor(features, y, path):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from training.train_s1_classifier import export_model

    model = HistGradientBoostingRegressor(
        loss="absolute_error",
        max_iter=200,
        max_depth=6,
        max_leaf_nodes=23,
        min_samples_leaf=35,
        early_stopping=False,
        random_state=42,
    ).fit(features, y)
    export_model(model, path)
    with np.load(path) as trees:
        np.testing.assert_allclose(model.predict(features), fp.sc._tree_scores(features, dict(trees)))


def train(workers):
    jobs = phase.acoustic_jobs()
    with mp.Pool(workers, initializer=logging.disable, initargs=(logging.WARNING,)) as pool:
        rows, delays = zip(*pool.imap(extract, jobs, chunksize=8))
    x, y = np.vstack(rows), np.concatenate(delays)
    print(len(jobs), len(y), np.percentile(y, [0, 5, 50, 95, 100]), flush=True)
    for name, features in (("delay", x[:, : 2 * LAGS]), ("cycle", x)):
        fit_regressor(features, y, OUT / f"{name}.npz")


@lru_cache(None)
def regressor(name):
    with np.load(OUT / f"{name}.npz") as d:
        return dict(d)


def ranked_pairs(first, peaks, scores):
    """Pick the most probable S2 proposal strictly inside each complete cycle."""
    left = peaks.searchsorted(first[:-1], side="right")
    right = peaks.searchsorted(first[1:])
    return [(int(start), int(peaks[a + scores[a:b].argmax()])) for start, a, b in zip(first, left, right) if b > a]


def delay_pairs(first, sr, probs, env=None, *, trees=None):
    if len(first) < 2:
        return []
    features = traces(first, sr, probs)[:-1] if env is None else cycle_features(first, sr, probs, env)
    if trees is None:
        trees = regressor("delay" if env is None else "cycle")
    seconds = fp.sc._tree_scores(features, trees)
    second = np.clip(first[:-1] + np.rint(seconds * sr).astype(int), first[:-1] + 1, first[1:] - 1)
    return list(zip(first[:-1].tolist(), second.tolist()))


def detect(raw, env, sr, probs, spec):
    peaks, x, prior = ns.candidates(raw, env, sr, probs, spec)
    x = x.astype(np.float32)
    features = np.column_stack((x, phase.context(peaks, sr, probs)))
    other, one, two = (fp.sc._tree_scores(features, phase.load("three", k)) for k in range(3))
    scores = {"low": fp.sc._tree_scores(x, uc.model("low", -1)), "three": one - np.logaddexp(other, two)}
    for name, score in scores.items():
        first, pairs = uc.decode(peaks, raw, sr, probs, score + prior)
        yield name, first, pairs
        yield name + "_delay", first, delay_pairs(first, sr, probs)
        if name == "low":
            yield "low_cycle", first, delay_pairs(first, sr, probs, env)
        if name == "three":
            yield "three_rank", first, ranked_pairs(first, peaks, two - np.logaddexp(other, one))


def manual(job):
    return uc.manual(job, detector=detect, phase_counts=phase.phase_counts)


def circor(job, detector=detect):
    path, annotation = job
    spans = fp.circor.load_tsv(annotation)
    s1, s2 = (np.asarray(fn(spans)) for fn in (fp.circor.s1_centers, fp.circor.s2_centers))
    with np.load(path) as z:
        d = dict(z)
    np.testing.assert_array_equal(d["labels"], s1)
    raw, env, sr, windows = d["raw"], d["env"], int(d["sr"]), d["windows"]
    noise = [dict(start=a, end=b) for a, b in d["noise"]]
    pred = {"baseline": phase.production(d, noise)}
    for key, first, pairs in detector(raw, env, sr, d["probs"], d["spec"]):
        pred[key] = uc.timeline(first, pairs, raw, env, sr, noise)
    return circor_counts(path, s1, s2, windows, pred)


def circor_counts(path, s1, s2, windows, pred):
    def inside(times):
        keep = np.zeros(len(times), bool)
        for a, b in windows:
            keep |= (times >= a) & (times <= b)
        return times[keep]

    rows = []
    for name, (first, second) in pred.items():
        for tol in (60, 100):
            key = path.stem, tol, name
            rows.append(("circor", *key, *fp.counts(s1, first, second, windows, False, tol / 1000)))
            rows.append(("circor_s2", *key, *fp.counts(s2, second, first, windows, False, tol / 1000)))
            rows.append(("circor_phase", *key, *phase.phase_counts(s1, s2, inside(first), inside(second), tol / 1000)))
    return rows


def evaluate_circor(workers, output, worker, *, extra_columns=()):
    import pandas as pd

    _, held = fp.circor.split_recordings(fp.circor.DEFAULT_ROOT)
    labels = {Path(w).name: t for w, t in held}
    jobs = [(p, labels[p.stem]) for p in sorted((CACHE / "circor").glob("*.npz"))]
    with mp.Pool(workers, initializer=logging.disable, initargs=(logging.WARNING,)) as pool:
        rows = [row for group in pool.imap(worker, jobs) for row in group]
    pd.DataFrame(rows, columns="group record tolerance model tp fn fp flip".split() + list(extra_columns)).to_csv(
        output / "circor.csv", index=False
    )
    print("circor", len(jobs), flush=True)


def evaluate(workers):
    evaluate_circor(workers, OUT, circor)
    uc.evaluate("manual", workers, output=OUT, worker=manual)


def report():
    import pandas as pd

    manual_rows = pd.read_csv(OUT / "manual.csv")
    public = pd.read_csv(OUT / "circor.csv")
    data = pd.concat([manual_rows, public])
    keys = ["group", "record", "tolerance", "model"]
    metrics = ["tp", "fn", "fp", "flip"]
    controls = ["baseline", "low", "three"]
    previous = pd.read_csv(phase.OUT / "circor_phase.csv")
    previous.columns = ["record", "model", "tolerance", *metrics]
    previous["group"] = "circor_phase"
    old = pd.concat([pd.read_csv(phase.OUT / "manual.csv"), previous])

    def matched(rows):
        return rows[rows.model.isin(controls)].set_index(keys)[metrics].sort_index()

    pd.testing.assert_frame_equal(matched(old), matched(data[data.group.isin(old.group)]))
    models = controls + ["low_cycle", "low_delay", "three_delay", "three_rank"]
    if (
        set(data.model) != set(models)
        or data.duplicated(keys).any()
        or not (data.groupby(keys[:-1]).size() == len(models)).all()
    ):
        raise ValueError("Incomplete or duplicate comparisons")
    data["errors"] = data.fn + data.fp
    totals = data.groupby(["group", "tolerance", "model"])[metrics + ["errors"]].sum()
    totals.to_csv("research/reports/unified-s2.csv")
    print(totals.errors.unstack().to_string())
    for group in ("outside_s2", "circor_s2", "phase", "circor_phase"):
        for tol in (60, 100):
            rows = data[(data.group == group) & (data.tolerance == tol)]
            metric = "flip" if group.endswith("phase") else "errors"
            scores = rows.pivot(index="record", columns="model", values=metric)
            if group.startswith("circor"):
                scores = scores.groupby(scores.index.str.split("_").str[0]).sum()
            draws = np.random.default_rng(42).integers(len(scores), size=(10000, len(scores)))
            for name in ("low_delay", "low_cycle"):
                delta = (scores[name] - scores.low).to_numpy()
                print(
                    group,
                    tol,
                    name,
                    scores[name].sum(),
                    "change, better, worse, interval",
                    delta.sum(),
                    (delta < 0).sum(),
                    (delta > 0).sum(),
                    np.percentile(delta[draws].sum(axis=1), [2.5, 97.5]),
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "evaluate", "report"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "report":
        report()
    else:
        (train if args.stage == "train" else evaluate)(args.workers)
