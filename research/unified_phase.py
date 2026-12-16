"""Learn S1 vs S2 with explicit acoustic labels and temporal frame context."""

import argparse
import multiprocessing as mp
from functools import lru_cache, partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import unified_check as uc
from .fit_ablation import CACHE, context_model, manual_training, training_candidates
from .noise_study import fp
from .unified_check import ns

OUT = Path("outputs/unified_phase")
WEIGHTED = ("mild", "hard", "local_low")
VARIANTS = ("low", "context", "acoustic", "acoustic_context", "three")


def context(peaks, sr, probs):
    """Mean S1/S2 probability in each successive 100 ms bin around a proposal."""
    frames = np.rint(peaks * (fp.fm.FRAME_RATE / sr)).astype(int)
    edges = np.rint(np.arange(-6, 7) * fp.fm.FRAME_RATE / 10).astype(int)
    bounds = np.clip(frames[:, None] + edges, 0, len(probs))
    sums = np.vstack((np.zeros(2), probs[:, 1:3].cumsum(axis=0, dtype=float)))
    mass = np.diff(sums[bounds], axis=1)
    return (mass / np.maximum(1, np.diff(bounds))[:, :, None]).reshape(len(peaks), 24).astype(np.float32)


def phase_targets(times, s1, s2):
    """Preserve S1 targets. Assign class 2 only if the nearest S2 proposal is not already S1."""
    second = ns.targets(times, s2)
    return np.where(s1, 1, 2 * second).astype(np.int8)


def extract(job):
    path, q, annotation = job
    manual = q is not None
    reference = fp.references(annotation) if manual else None
    spans = fp.manual._load_annotation_states(annotation) if manual else fp.circor.load_tsv(annotation)
    second = np.asarray(fp.circor.s2_centers(spans))
    d, peaks, probs, valid, y = training_candidates(path, q, reference)
    sr = int(d["sr"])
    return context(peaks, sr, probs)[valid], phase_targets(peaks / sr, y, second)[valid]


def acoustic_jobs():
    refs = {Path(w).name: ref for _, w, ref in fp.manual._collect_labeled_wav_files("inputs")}
    jobs = [(p, q, refs[p.stem]) for p, q in manual_training().items()]
    training, _ = fp.circor.split_recordings(fp.circor.DEFAULT_ROOT)
    labels = {Path(w).name: t for w, t in training}
    jobs.extend((p, None, labels[p.stem]) for p in sorted((CACHE / "fit").glob("*.npz")))
    return jobs


def prepare(workers):
    jobs = acoustic_jobs()
    with mp.Pool(workers) as pool:
        extra, targets = zip(*pool.imap(extract, jobs, chunksize=8))
    y = np.concatenate(targets)
    with np.load(ns.OUT / "original.npz") as d:
        np.testing.assert_array_equal(y == 1, d["y"])
    np.savez(OUT / "labels.npz", extra=np.vstack(extra), y=y)
    print("acoustic targets", np.bincount(y), flush=True)


def training_weights(x, classes, strength):
    """Emphasize labeled sounds for which the frame network favors the other phase."""
    opposite = np.where(classes == 1, x[:, 84], np.where(classes == 2, x[:, 83], 0))
    return 1.0 + strength * opposite.astype(float)


def fit(job):
    from training.train_s1_classifier import export_model

    name, fold = job
    weighted = name in ("mild", "hard")
    with np.load(OUT / "labels.npz") as labels, np.load(ns.OUT / "original.npz") as d:
        classes = labels["y"]
        x = [d["x"] if weighted else np.column_stack((d["x"], labels["extra"]))]
        y = [labels["y"] if name == "three" else d["y"]]
    if name == "context" or weighted:
        split = ns.folds(sorted(ns.rows()))
        for record in sorted(split):
            if split[record] == fold:
                continue
            with np.load(ns.OUT / (record + ".npz")) as d:
                keep = d["valid"] & d["exercise"]
                features = d["x"][keep]
                if not weighted:
                    extra = context(d["peaks"][keep], int(d["sr"]), d["probs"])
                    features = np.column_stack((features, extra))
                x.append(features)
                y.append(d["y"][keep])
    weights = np.ones(sum(map(len, y)))
    weights[len(y[0]) :] = 0.01
    if weighted:
        weights[: len(y[0])] = training_weights(x[0], classes, 1 if name == "mild" else 4)
    model = context_model()
    model.fit(np.vstack(x), np.concatenate(y), sample_weight=weights)
    # Export the three logits of a single softmax fit in the engine's tree format.
    if name == "three":
        for k in range(3):
            head = SimpleNamespace(
                _predictors=[[trees[k]] for trees in model._predictors],
                _baseline_prediction=model._baseline_prediction[:, k],
                max_depth=model.max_depth,
            )
            export_model(head, OUT / f"three_{k}.npz")
    else:
        export_model(model, OUT / f"{name}_{fold}.npz")
    return job, len(weights)


def train(workers):
    OUT.mkdir(parents=True, exist_ok=True)
    prepare(workers)
    jobs = [("three", -1), ("acoustic_context", -1)] + [
        (m, k) for k in range(-1, 5) for m in ("context", "mild", "hard")
    ]
    with mp.Pool(workers) as pool:
        for result in pool.imap_unordered(fit, jobs):
            print(result, flush=True)


@lru_cache(None)
def load(name, fold):
    with np.load(OUT / f"{name}_{fold}.npz") as z:
        return dict(z)


def phase_logits(x):
    other, first, second = (fp.sc._tree_scores(x, load("three", k)) for k in range(3))
    return first - np.logaddexp(other, second)


def scores(d, fold, variants=VARIANTS):
    x = d["x"]
    if variants == WEIGHTED:
        for name in ("mild", "hard"):
            yield name, fp.sc._tree_scores(x, load(name, fold)) + d["prior"]
        local = ns.augment(x, d["peaks"], int(d["sr"]), d["probs"])
        yield "local_low", fp.sc._tree_scores(local, uc.model("local_low", fold)) + d["prior"]
        return
    augmented = np.column_stack((x, context(d["peaks"], int(d["sr"]), d["probs"])))
    for name, features, trees in (
        ("low", x, uc.model("low", fold)),
        ("context", augmented, load("context", fold)),
        ("acoustic", x, uc.model("acoustic", -1)),
        ("acoustic_context", augmented, load("acoustic_context", -1)),
    ):
        yield name, fp.sc._tree_scores(features, trees) + d["prior"]
    yield "three", phase_logits(augmented) + d["prior"]


def detect(raw, env, sr, probs, spec, variants=VARIANTS):
    if not len(raw) and not len(
        fp.sc.frame_candidates(raw, env, sr, probs, fp.DEFAULT_PARAMS["s1_frame_candidate_threshold"])
    ):
        for name in variants:
            yield name, raw, []
        return
    peaks, x, prior = ns.candidates(raw, env, sr, probs, spec)
    d = dict(peaks=peaks, x=x.astype(np.float32), prior=prior, probs=probs, sr=sr)
    for key, evidence in scores(d, -1, variants):
        if key in variants:
            yield key, *uc.decode(peaks, raw, sr, probs, evidence)


def phase_counts(s1, s2, first, second, tol):
    """Match mutually nearest centers ignoring class, then count opposite labels."""
    ref, pred = np.r_[s1, s2], np.r_[first, second]
    if not len(ref) or not len(pred):
        return 0, len(ref), len(pred), 0

    def nearest(times, other):
        order = other.argsort()
        j = other[order].searchsorted(times)
        a, b = order[np.maximum(0, j - 1)], order[np.minimum(j, len(order) - 1)]
        return np.where(abs(times - other[a]) <= abs(times - other[b]), a, b)

    j = nearest(ref, pred)
    hit = (nearest(pred, ref)[j] == np.arange(len(ref))) & (abs(pred[j] - ref) <= tol)
    swapped = (np.arange(len(ref)) < len(s1)) != (j < len(first))
    correct = np.count_nonzero(hit & ~swapped)
    return correct, len(ref) - correct, len(pred) - correct, np.count_nonzero(hit & swapped)


def manual(job, variants):
    return uc.manual(job, detector=partial(detect, variants=variants), phase_counts=phase_counts)


def public(path, variants):
    return uc.public(path, detector=detect, variants=variants)


def auricle(job, variants):
    return uc.auricle(job, scorer=partial(scores, variants=variants))


def production(d, noise, *, params=None):
    raw, env, sr, probs, spec = d["raw"], d["env"], int(d["sr"]), d["probs"], d["spec"]
    p = fp.DEFAULT_PARAMS if params is None else params
    refined = fp.sc.refine_s1_candidates(
        raw,
        env,
        sr,
        d["first"],
        d["pairs"].tolist(),
        probs,
        p["s1_frame_candidate_threshold"],
        p["s1_frame_evidence_weight"],
        p["s1_frame_evidence_clip"],
        spec,
    )
    first, pairs = refined[:2] if refined is not None else (d["first"], d["pairs"].tolist())
    data = dict(s1_s2_pairs=pairs, noise_event_segments=noise, s1_classifier_applied=refined is not None)
    fp.run.run_pass3_correction(first, raw, data, env, sr, dict(p, pass3_calculate_large_gaps=False))
    return uc.sounds(data, sr)


def circor_phase(job):
    """Count actual S1/S2 confusion on held-out acoustic labels, not just missed S1s near a predicted S2."""
    path, annotation = job
    spans = fp.circor.load_tsv(annotation)
    s1, s2 = (np.asarray(fn(spans)) for fn in (fp.circor.s1_centers, fp.circor.s2_centers))
    with np.load(path) as z:
        d = dict(z)
    np.testing.assert_array_equal(d["labels"], s1)
    raw, env, sr, probs, spec = d["raw"], d["env"], int(d["sr"]), d["probs"], d["spec"]
    noise = [dict(start=a, end=b) for a, b in d["noise"]]
    pred = {"baseline": production(d, noise)}
    for variants in (VARIANTS, WEIGHTED):
        for key, first, pairs in detect(raw, env, sr, probs, spec, variants):
            pred[key] = uc.timeline(first, pairs, raw, env, sr, noise)

    def inside(times):
        keep = np.zeros(len(times), bool)
        for a, b in d["windows"]:
            keep |= (times >= a) & (times <= b)
        return times[keep]

    return [
        (path.stem, name, tol, *phase_counts(s1, s2, inside(a), inside(b), tol / 1000))
        for name, (a, b) in pred.items()
        for tol in (60, 100)
    ]


def circor_check(workers):
    import pandas as pd

    _, held = fp.circor.split_recordings(fp.circor.DEFAULT_ROOT)
    labels = {Path(w).name: t for w, t in held}
    jobs = [(p, labels[p.stem]) for p in sorted((CACHE / "circor").glob("*.npz"))]
    with mp.Pool(workers) as pool:
        rows = [row for group in pool.imap(circor_phase, jobs) for row in group]
    table = pd.DataFrame(rows, columns="record model tolerance correct missed extra swaps".split())
    table.to_csv(OUT / "circor_phase.csv", index=False)
    totals = table.groupby(["tolerance", "model"])[["correct", "missed", "extra", "swaps"]].sum()
    totals.to_csv("research/reports/unified-phase-circor.csv")
    print(totals)


def summarize():
    import pandas as pd

    scores, totals = uc.paired_results(OUT, VARIANTS)
    other, more = uc.paired_results(OUT / "weighted", WEIGHTED)
    keys = ["group", "record", "tolerance"]

    def baseline(df):
        return df[df.model == "baseline"].set_index(keys).sort_index()

    pd.testing.assert_frame_equal(baseline(scores), baseline(other))
    scores = pd.concat([scores, other[other.model != "baseline"]])
    totals = pd.concat([totals, more[more.index.get_level_values("model") != "baseline"]]).sort_index()
    phase = scores[scores.group == "phase"]
    if set(phase.record) != set(scores[scores.group == "outside"].record):
        raise ValueError("Phase results must cover every recording outside training")
    totals.to_csv("research/reports/unified-phase.csv", float_format="%.5f")
    circor = pd.read_csv(OUT / "circor_phase.csv")
    circor["subject"] = circor.record.str.split("_").str[0]
    for tol in (60, 100):
        manual_swaps = phase[phase.tolerance == tol].pivot(index="record", columns="model", values="flip")
        by_subject = circor[circor.tolerance == tol].groupby(["subject", "model"]).swaps.sum().unstack()
        for group, swaps in [("manual", manual_swaps), ("circor", by_subject)]:
            print(group, tol, len(swaps))
            compare_swaps(swaps)


def compare_swaps(swaps):
    draws = np.random.default_rng(42).integers(len(swaps), size=(10000, len(swaps)))
    for name in VARIANTS[1:] + WEIGHTED:
        delta = (swaps[name] - swaps.low).to_numpy()
        print(
            name,
            "swap change, better/worse, paired 95% interval",
            delta.sum(),
            (delta < 0).sum(),
            (delta > 0).sum(),
            np.percentile(delta[draws].sum(axis=1), [2.5, 97.5]),
        )


if __name__ == "__main__":
    workers = {"public": public, "manual": manual, "auricle": auricle}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", *workers, "circor", "report"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--weighted", action="store_true")
    args = parser.parse_args()
    if args.stage == "train":
        train(args.workers)
    elif args.stage == "circor":
        circor_check(args.workers)
    elif args.stage == "report":
        summarize()
    else:
        out = OUT / "weighted" if args.weighted else OUT
        out.mkdir(exist_ok=True)
        worker = partial(workers[args.stage], variants=WEIGHTED if args.weighted else VARIANTS)
        uc.evaluate(args.stage, args.workers, output=out, worker=worker)
