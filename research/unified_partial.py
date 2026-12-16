"""Train unified acoustic models with partial manual labels and full CirCor labels."""

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import unified_check as uc, unified_phase as phase, unified_s2 as s2
from .noise_study import fp
from .unified_check import ns

OUT = Path("outputs/unified_partial")
NON_S1 = 3


def partial_loss(logits, target, *, weight, ignore_index):
    """A manual negative earns the combined probability of background and S2."""
    import torch

    logp = logits.log_softmax(dim=1)
    merged = torch.logaddexp(logp[:, 0], logp[:, 2])
    return torch.nn.functional.nll_loss(
        torch.cat((logp, merged[:, None]), dim=1),
        target,
        weight=torch.cat((weight, weight[:1])),
        ignore_index=ignore_index,
    )


def sources():
    # Use the previous archive only to identify the original 53 training files.
    return [(path, q is not None, ref) for path, q, ref in phase.acoustic_jobs()]


def frame_targets(spans, length, manual):
    from training.train_frame_model import frame_labels

    if not manual:
        return frame_labels(spans, length)
    spans = [(a, b, k) for a, b, k in spans if k != "noisy"]
    coverage = [(a, b, "diastole") for a, b in fp.circor.labeled_windows(spans)]
    y = frame_labels(coverage + [s for s in spans if s[2] == "S1"], length)
    y[y == 0] = NON_S1
    return y


def frames():
    import torch
    from training.train_frame_model import predict, source_group, train_one

    device = "cuda" if torch.cuda.is_available() else "cpu"
    records = []
    for path, manual, ref in sources():
        with np.load(path) as d:
            x = d["spec"]
        spans = fp.manual._load_annotation_states(ref) if manual else fp.circor.load_tsv(ref)
        group = source_group(Path(ref)) if manual else path.stem.split("_")[0]
        records.append(dict(x=x, y=frame_targets(spans, len(x), manual), path=path, group=(manual, group)))
    groups = {}
    for r in records:
        groups.setdefault(r["group"], []).append(r)
    loads = np.zeros(3, int)
    for key in sorted(groups, key=lambda k: (-sum(len(r["x"]) for r in groups[k]), k)):
        fold = int(loads.argmin())
        for r in groups[key]:
            r["fold"] = fold
            loads[fold] += len(r["x"])
    print(device, len(records), loads, flush=True)
    for fold in range(4):
        train = [r for r in records if r["fold"] != fold]
        net = train_one(train, 4000, 42 + fold, device, loss_fn=partial_loss)
        if fold == 3:
            np.savez(OUT / "frames.npz", **net.export())
        for r in records:
            if r["fold"] == fold:
                np.save(OUT / (r["path"].stem + ".npy"), predict(net, r["x"], device))
        print("trained", fold, len(train), flush=True)


def extract(job):
    path, manual, ref = job
    q = np.load(OUT / (path.stem + ".npy"))
    reference = fp.references(ref) if manual else None
    d, peaks, probs, valid, y = phase.training_candidates(path, q, reference)
    sr = int(d["sr"])
    x = ns.features(peaks, d["env"], sr, probs, d["spec"]).astype(np.float32)
    cycle = None
    if not manual:
        spans = fp.circor.load_tsv(ref)
        np.testing.assert_array_equal(fp.circor.s1_centers(spans), d["labels"])
        second = np.asarray(fp.circor.s2_centers(spans))
        first = uc.center(peaks[valid & (y == 1)], d["raw"], sr)
        j, delay = s2.targets(first / sr, second, d["windows"])
        cycle = s2.cycle_features(first, sr, probs, d["env"])[j], delay
    return x[valid], y[valid], cycle


def train(workers):
    import multiprocessing as mp
    from training.train_s1_classifier import export_model

    jobs = sources()
    with mp.Pool(workers) as pool:
        rows, labels, cycles = zip(*pool.imap(extract, jobs, chunksize=4))
    x, y = np.vstack(rows), np.concatenate(labels)
    features, delays = zip(*(c for c in cycles if c is not None))
    print("S1 proposals, positives, CirCor cycles", len(y), y.sum(), sum(map(len, delays)), flush=True)
    model = uc.context_model().fit(x, y)
    export_model(model, OUT / "s1.npz")
    np.testing.assert_allclose(model.decision_function(x), fp.sc._tree_scores(x, load("s1")))
    s2.fit_regressor(np.vstack(features), np.concatenate(delays), OUT / "cycle.npz")


@lru_cache(None)
def load(name):
    with np.load(OUT / f"{name}.npz") as d:
        return dict(d)


def detect(raw, env, sr, probs, spec, variants=None):
    # Never use production probabilities, even on the public cache.
    probs = fp.fm.predict_frames(spec, load("frames"))
    yield "partial", *decode(raw, env, sr, probs, spec)


def decode(raw, env, sr, probs, spec):
    if not len(raw) and not len(
        fp.sc.frame_candidates(raw, env, sr, probs, fp.DEFAULT_PARAMS["s1_frame_candidate_threshold"])
    ):
        return raw, []
    peaks, x, prior = ns.candidates(raw, env, sr, probs, spec)
    evidence = fp.sc._tree_scores(x.astype(np.float32), load("s1")) + prior
    chosen = fp.sc._decode_cycles(peaks / sr, evidence, interval_cost=uc.short_cost)
    first = uc.center(peaks[chosen], raw, sr)
    return first, s2.delay_pairs(first, sr, probs, env, trees=load("cycle"))


def manual(job):
    return uc.manual(job, detector=detect, s1_only=True)


def circor(job):
    return s2.circor(job, detector=detect)


def public(path):
    return uc.public(path, detector=detect, variants=("partial",))


def report():
    import pandas as pd

    keys = ["group", "record", "tolerance"]
    metrics = ["tp", "fn", "fp", "flip"]
    parts = []
    for name in ("manual", "circor", "public"):
        data = pd.read_csv(OUT / f"{name}.csv")
        previous = phase.OUT if name == "public" else s2.OUT
        old = pd.read_csv(previous / f"{name}.csv")
        if name == "manual":
            old = old[old.group.isin(["manual", "outside", "irregular", "tempo"])]
        if name == "public":
            # The dedicated CirCor run includes S2 and phase as well.
            old, data = (d[d.group != "circor"] for d in (old, data))

        def subset(d, model):
            return d[d.model == model].set_index(keys, verify_integrity=True)[metrics].sort_index()

        base = subset(data, "baseline")
        pd.testing.assert_frame_equal(base, subset(old, "baseline"))
        pd.testing.assert_index_equal(base.index, subset(data, "partial").index)
        parts.append(data)
        if name != "public":
            parts.append(old[old.model == "low_cycle"])

    data = pd.concat(parts, ignore_index=True)
    data["errors"] = data.fn + data.fp
    totals = data.groupby(["group", "tolerance", "model"])[metrics + ["errors"]].sum()
    totals.to_csv("research/reports/unified-partial.csv")
    print(totals.errors.unstack().to_string())
    for group in ("outside", "irregular", "tempo", "circor", "circor_s2", "circor_phase"):
        for tol in (60, 100):
            rows = data[(data.group == group) & (data.tolerance == tol)]
            metric = "flip" if group == "circor_phase" else "errors"
            scores = rows.pivot(index="record", columns="model", values=metric)
            if group.startswith("circor"):
                scores = scores.groupby(scores.index.str.split("_").str[0]).sum()
            draws = np.random.default_rng(42).integers(len(scores), size=(10000, len(scores)))
            for control in ("baseline", "low_cycle"):
                delta = (scores.partial - scores[control]).to_numpy()
                print(
                    group,
                    tol,
                    control,
                    len(scores),
                    "change, better, worse, 95% interval",
                    delta.sum(),
                    (delta < 0).sum(),
                    (delta > 0).sum(),
                    np.percentile(delta[draws].sum(axis=1), [2.5, 97.5]),
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("frames", "train", "manual", "circor", "public", "report"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "frames":
        frames()
    elif args.stage == "train":
        train(args.workers)
    elif args.stage == "circor":
        s2.evaluate_circor(args.workers, OUT, circor)
    elif args.stage == "report":
        report()
    else:
        uc.evaluate(args.stage, args.workers, output=OUT, worker=manual if args.stage == "manual" else public)


if __name__ == "__main__":
    main()
