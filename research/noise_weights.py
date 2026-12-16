"""Test lower ECG supervision weights and local heart sound resemblance on Auricle."""

import argparse
import multiprocessing as mp

import numpy as np

from . import noise_study as ns
from .noise_study import local_features

WEIGHTS = {"medium": 0.2, "tenth": 0.10, "light": 0.05, "low": 0.01}


# Advance models with fewer pooled manual errors than the simplified detector.
SELECTED = ["light", "low", "local_light", "local_low"]


def fit(job):
    return ns.fit(job, weight=WEIGHTS[job[0].removeprefix("local_")])


def train(models, folds, workers):
    split = ns.folds(sorted(ns.rows()))
    with mp.Pool(workers) as pool:
        for result in pool.imap_unordered(fit, [(m, k, split) for k in folds for m in models]):
            print(result, flush=True)


def training_context(job):
    from .fit_ablation import training_candidates

    path, q, ref = job
    d, peaks, probs, valid, y = training_candidates(path, q, ns.fp.references(ref) if ref else None)
    sr = int(d["sr"])
    x = ns.features(peaks, d["env"], sr, probs, d["spec"]).astype(np.float32)
    return x[valid], y[valid], local_features(x, peaks, sr, probs)[valid]


def prepare(workers):
    from .fit_ablation import CACHE, manual_training
    from pathlib import Path

    refs = {Path(w).name: a for _, w, a in ns.fp.manual._collect_labeled_wav_files("inputs")}
    jobs = [(p, q, refs[p.stem]) for p, q in manual_training().items()]
    jobs.extend((p, None, None) for p in sorted((CACHE / "fit").glob("*.npz")))
    with mp.Pool(workers) as pool:
        x, y, local = zip(*pool.imap(training_context, jobs, chunksize=8))
    with np.load(ns.OUT / "original.npz") as orig:
        np.testing.assert_array_equal(np.vstack(x), orig["x"])
        np.testing.assert_array_equal(np.concatenate(y), orig["y"])
    np.save(ns.OUT / "local.npy", np.vstack(local))


def report(manual, auricle, selected):
    import pandas as pd

    old = pd.read_csv(ns.OUT / "results.csv")
    controls = ["simplified", "both"]
    screen = pd.concat([old[(old.dataset == "manual") & old.model.isin(controls)], manual])
    totals = screen.groupby(["group", "tolerance", "model"])[["tp", "fn", "fp"]].sum()
    totals.to_csv(ns.OUT / "weight_screen.csv")
    frames = [old[old.model.isin(controls)], manual[manual.model.isin(selected)], auricle]
    scores = pd.concat(frames, ignore_index=True)
    split = ns.folds(sorted(ns.rows()))
    sessions = scores[scores.dataset == "auricle"]
    if not sessions.record.map(split).eq(sessions.fold).all():
        raise ValueError("Inconsistent participant folds")
    path = ns.OUT / "weights.csv"
    scores.to_csv(path, index=False)
    contrasts = [(base, model) for model in selected for base in controls]
    contrasts += [(m[6:], m) for m in selected if m.startswith("local_") and m[6:] in selected]
    ns.summarize(path, controls + selected, contrasts)


if __name__ == "__main__":
    import pandas as pd

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("manual", "auricle", "report"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    screen = ns.OUT / "weight_manual.csv"
    held_out = ns.OUT / "weight_auricle.csv"
    models = [prefix + v for v in WEIGHTS for prefix in ("", "local_")]
    if args.stage == "manual":
        prepare(args.workers)
        train(models, [-1], args.workers)
        reduced_bonus = ["half_" + m for m in ["both", *SELECTED]]
        ns.evaluate(args.workers, models + reduced_bonus, screen, datasets=["manual"])
    elif args.stage == "auricle":
        train(SELECTED, range(5), args.workers)
        ns.evaluate(args.workers, SELECTED, held_out, datasets=["auricle"])
    else:
        report(pd.read_csv(screen), pd.read_csv(held_out), SELECTED)
