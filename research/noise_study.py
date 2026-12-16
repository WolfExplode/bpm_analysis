"""Cross-participant Auricle training for the single simplified S1 classifier."""

import argparse
import json
import logging
import multiprocessing as mp
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from benchmarking.adapters.auricle import channel_reader
from benchmarking.datasets import ROOT
from . import frame_prior as fp
from .auricle_diagnostics import LAG
from .auricle_summary import reference_masks
from .fit_ablation import context_features
from .transition import directional_prior

OUT = Path("outputs/noise_study")


def acoustic_context(peaks, sr, spec):
    """Estimate the surrounding floor, spread and local contrast in four bands."""
    bands = np.column_stack([x.mean(axis=1) for x in np.split(spec, [4, 10, 19], axis=1)])
    frames = np.rint(peaks * (fp.fm.FRAME_RATE / sr)).astype(int)

    def sample(offsets):
        return bands[(frames[:, None] + offsets).clip(0, len(spec) - 1)]

    background = sample(np.r_[-100:-9:3, 10:101:3])
    low, high = np.percentile(background, [20, 80], axis=1)
    peak = sample(np.arange(-3, 4)).max(axis=1)
    return np.column_stack((low, high - low, peak - low))


def features(peaks, env, sr, probs, spec):
    x = context_features(peaks, env, sr, peaks[:0], probs, spec)
    return np.column_stack((x, acoustic_context(peaks, sr, spec)))


def candidates(raw, env, sr, probs, spec):
    threshold = fp.DEFAULT_PARAMS["s1_frame_candidate_threshold"]
    peaks = np.union1d(raw, fp.sc.frame_candidates(raw, env, sr, probs, threshold))
    _, support, _ = fp.frame_seeds(peaks, sr, probs)
    first, second = directional_prior(peaks / sr, probs)
    return peaks, features(peaks, env, sr, probs, spec), first - second + support


def targets(times, refs):
    """Assign at most one training peak per ECG reference, as for manual training."""
    y = np.zeros(len(times), dtype=bool)
    if len(times):
        j = times.searchsorted(refs)
        a, b = np.maximum(0, j - 1), np.minimum(len(times) - 1, j)
        i = np.where(abs(times[a] - refs) <= abs(times[b] - refs), a, b)
        y[i[abs(times[i] - refs) <= 0.09]] = True
    return y


def extract(job):
    path, row, noise = job
    read, _, length = channel_reader(path)
    assert length == row["length"]
    pcg = read("Digital_Stethoscope")
    pcg = np.nan_to_num(pcg - np.nanmedian(pcg))
    params = dict(fp.DEFAULT_PARAMS)
    with tempfile.TemporaryDirectory() as folder:
        wav = Path(folder) / "pcg.wav"
        sf.write(wav, pcg * (0.9 / (np.max(np.abs(pcg)) or 1)), 1000, subtype="FLOAT")
        band, sr, floor, _, _, clean, audio = fp.run.preprocess_audio(str(wav), params, None)
    env = band if clean is None else clean
    raw = fp.envelope_candidates(env, sr, params, floor.values)
    probs, spec = fp.fm.analyse_frames(audio, sr)
    peaks, x, prior = candidates(raw, env, sr, probs, spec)
    refs, masks, _, live, _ = reference_masks(row, LAG)
    ms = (peaks / sr * 1000).astype(int).clip(0, length - 1)
    y = targets(peaks / sr, refs)
    np.savez(
        OUT / path.stem,
        x=x.astype(np.float32),
        y=y,
        valid=live[ms],
        exercise=masks["exercise"][ms],
        peaks=peaks,
        prior=prior,
        raw=raw,
        env=env,
        sr=sr,
        probs=probs,
        noise=noise,
    )
    return path.stem


def rows():
    with open("outputs/auricle.jsonl") as f:
        return {r["record"]: r for r in map(json.loads, f)}


def prepare(workers):
    base = rows()
    with open("outputs/aur_compare.jsonl") as f:
        noise = {r["record"]: r["noise"] for r in map(json.loads, f)}
    paths = sorted((ROOT / "auricle-1.0.1").rglob("*.hea"))
    assert len(paths) == len(base) == len(noise) > 0
    jobs = [(p, base[p.stem], noise[p.stem]) for p in paths if not (OUT / (p.stem + ".npz")).exists()]
    with mp.Pool(workers, initializer=logging.disable, initargs=(logging.WARNING,)) as pool:
        for i, record in enumerate(pool.imap_unordered(extract, jobs)):
            print(i + 1, record, flush=True)


def original_rows(job):
    from .fit_ablation import training_candidates

    path, q, ref = job
    d, peaks, probs, valid, y = training_candidates(path, q, fp.references(ref) if ref else None)
    x = features(peaks, d["env"], int(d["sr"]), probs, d["spec"])
    return x[valid].astype(np.float32), y[valid]


def original(workers):
    from .fit_ablation import CACHE, manual_training
    from .cache_s1_study import extract as cache_manual

    refs = {Path(w).name: a for _, w, a in fp.manual._collect_labeled_wav_files("inputs")}
    jobs = [(p, q, refs[p.stem]) for p, q in manual_training().items()]
    jobs.extend((p, None, None) for p in sorted((CACHE / "fit").glob("*.npz")))
    with mp.Pool(workers) as pool:
        x, y = zip(*pool.imap(original_rows, jobs, chunksize=8))
        np.savez(OUT / "original", x=np.vstack(x), y=np.concatenate(y))
        for _, w, a in fp.manual._collect_labeled_wav_files("inputs"):
            if not (CACHE / "manual" / (Path(w).name + ".npz")).exists():
                print(w, cache_manual(("manual", Path(w), a)), flush=True)


MODELS = ("simplified", "refit", "acoustic", "exercise", "both")
N_CONTEXT = 12


def folds(names):
    from sklearn.model_selection import GroupKFold

    people = [n.rsplit("_", 1)[0] for n in names]
    return {names[i]: k for k, (_, test) in enumerate(GroupKFold(5).split(names, groups=people)) for i in test}


def local_features(x, peaks, sr, probs):
    """Compare a candidate with nearby likely S1s, S2s and low-confidence sounds."""
    times = peaks / sr
    evidence = fp.fm.peak_features(times, probs)[:, :2]
    # Sample the normalized four-band peak contrast and six envelope shape offsets.
    shape = np.column_stack((x[:, -4:], x[:, 26:32]))
    shape /= np.maximum(np.linalg.norm(shape, axis=1, keepdims=True), 1e-6)
    left, right = times.searchsorted(times - 6), times.searchsorted(times + 6)
    # Exclude the candidate and any alternate proposals for the same sound.
    a, b = times.searchsorted(times - 0.12), times.searchsorted(times + 0.12)

    def nearby(values):
        sums = np.vstack((np.zeros(values.shape[1]), values.cumsum(axis=0, dtype=float)))
        return (sums[a] - sums[left]) + (sums[right] - sums[b])

    other = np.maximum(0, 1 - evidence.sum(axis=1))
    result = []
    for p in (*evidence.T, other):
        weights = p[:, None] ** 2
        template = nearby(weights * shape)
        scale = np.maximum(nearby(weights)[:, 0], 1e-6)
        result.extend([(template * shape).sum(axis=1) / scale, np.linalg.norm(template, axis=1) / scale])
    # Contrast against low-confidence events and against S2.
    result.extend([result[0] - result[4], result[0] - result[2]])
    return np.column_stack(result).astype(np.float32)


def augment(x, peaks, sr, probs):
    return np.column_stack((x, local_features(x, peaks, sr, probs)))


def fit(job, *, weight=0.5):
    from training.train_s1_classifier import export_model
    from .fit_ablation import context_model

    variant, fold, split = job
    with np.load(OUT / "original.npz") as data:
        x, y = [data["x"]], [data["y"]]
    if variant.startswith("local_"):
        x[0] = np.column_stack((x[0], np.load(OUT / "local.npy")))
    if variant not in ("acoustic", "refit"):
        for name in sorted(split):
            if split[name] == fold:
                continue
            with np.load(OUT / (name + ".npz")) as data:
                keep = data["valid"] & data["exercise"]
                if keep.any():
                    features = data["x"]
                    if variant.startswith("local_"):
                        features = augment(features, data["peaks"], int(data["sr"]), data["probs"])
                    x.append(features[keep])
                    y.append(data["y"][keep])
    weights = np.ones(sum(map(len, y)))
    weights[len(y[0]) :] = weight
    matrix = np.vstack(x)
    if variant in ("exercise", "refit"):
        matrix = matrix[:, :-N_CONTEXT]
    model = context_model()
    model.fit(matrix, np.concatenate(y), sample_weight=weights)
    export_model(model, OUT / f"{variant}_{fold}.npz")
    return variant, fold, len(weights)


def train(workers):
    split = folds(sorted(rows()))
    jobs = [(variant, k, split) for k in [-1, *range(5)] for variant in ("exercise", "both")]
    jobs.extend((v, -1, split) for v in ("acoustic", "refit"))
    with mp.Pool(workers) as pool:
        for result in pool.imap_unordered(fit, jobs):
            print(result, flush=True)


def predict(data, model, fold):
    from .short_cycles import short_cost
    from .transition import center

    peaks, raw, sr = data["peaks"], data["raw"], int(data["sr"])
    # The decoder normally adds one logit per selected beat.
    penalty = 0.5 if model.startswith("half_") else 0
    model = model.removeprefix("half_")
    if model == "simplified":
        trees = fp.study_model("live")
        x = data["x"]
        assert x.dtype == np.float64
    else:
        with np.load(OUT / f"{model}_{-1 if model in ('refit', 'acoustic') else fold}.npz") as z:
            trees = dict(z)
        x = data["x"].astype(np.float32, copy=False)
        if model.startswith("local_"):
            x = augment(x, peaks, sr, data["probs"])
    scores = fp.sc._tree_scores(x, trees) + data["prior"] - penalty
    mask = fp.sc._decode_cycles(peaks / sr, scores, interval_cost=short_cost)
    first = center(peaks[mask], raw, sr)
    pairs = fp.frame_pairs(first, raw, sr, data["probs"], after=0.10, before=0.08)
    noise = [dict(start=a, end=b) for a, b in data["noise"]]
    result = dict(s1_s2_pairs=pairs, noise_event_segments=noise, s1_classifier_applied=True)
    fp.run.run_pass3_correction(
        first, raw, result, data["env"], sr, dict(fp.DEFAULT_PARAMS, pass3_calculate_large_gaps=False)
    )
    return [
        np.array([(a + b) / 2 / sr for a, b, k, _ in result["pass3_state_boundaries"] if k == kind])
        for kind in ("S1", "S2")
    ]


def auricle(job):
    from .auricle_summary import event_counts

    row, fold, models, baseline = job
    name = row["record"]
    refs, masks, _, live, _ = reference_masks(row, LAG)
    result = []
    with np.load(OUT / (name + ".npz")) as z:
        data = dict(z)
    for model in models:
        pred = baseline if model == "simplified" else predict(data, model, fold)
        for tol in (100, 60):
            events = event_counts(refs, *pred, tol / 1000)
            for group in ("all", "rest", "exercise", "onset", "sustained", "recovery", "tempo", "exercise_tempo"):
                counts = []
                for times in events.values():
                    t = times[(times >= 0) & (times < len(live))]
                    counts.append(int((masks[group][t] & live[t]).sum()))
                result.append(("auricle", name, fold, group, tol, model, *counts))
    return result


def manual(job):
    from .local_s1_groups import irregular_windows, transition_windows

    path, ref, fitted, models = job
    with np.load(path) as z:
        data = {key: z[key] for key in ("env", "sr", "raw", "probs", "spec", "noise")}
    peaks, x, prior = candidates(data["raw"], data["env"], int(data["sr"]), data["probs"], data["spec"])
    data.update(peaks=peaks, x=x, prior=prior)
    refs, windows = fp.references(ref)
    groups = {"all": None}
    if not fitted:
        groups.update(outside=None, irregular=irregular_windows(refs, windows), tempo=transition_windows(refs, windows))
    result = []
    for model in models:
        pred = predict(data, model, -1)
        for tol in (100, 60):
            for group, regions in groups.items():
                counts = fp.counts(refs, *pred, windows, True, tol / 1000, regions=regions)
                result.append(("manual", path.stem, -1, group, tol, model, *counts))
    return result


def evaluate(workers, models, output, *, datasets=("manual", "auricle")):
    import csv
    from .fit_ablation import CACHE, manual_training

    base = rows()
    split = folds(sorted(base))
    fitted = manual_training()
    tasks = []
    for _, w, ref in fp.manual._collect_labeled_wav_files("inputs"):
        path = CACHE / "manual" / (Path(w).name + ".npz")
        tasks.append((path, ref, path in fitted, models))
    # Preserve original double-precision tree decisions for the frozen baseline.
    with open("outputs/aur_compare.jsonl") as f:
        baseline = {r["record"]: r["simplified"] for r in map(json.loads, f)}
    sessions = [(base[n], split[n], models, baseline[n]) for n in sorted(base)]
    with (
        mp.Pool(workers, initializer=logging.disable, initargs=(logging.WARNING,)) as pool,
        output.open("w", encoding="utf8", newline="") as stream,
    ):
        writer = csv.writer(stream)
        writer.writerow("dataset record fold group tolerance model tp fn fp flip".split())
        for dataset, fn, jobs in [("manual", manual, tasks), ("auricle", auricle, sessions)]:
            if dataset not in datasets:
                continue
            for i, result in enumerate(pool.imap(fn, jobs)):
                writer.writerows(result)
                if i % 10 == 0:
                    print(fn.__name__, i, flush=True)
                    stream.flush()


def summarize(source, models=MODELS, contrasts=None):
    """Pool counts and compare participant-level exercise F1 with paired resampling."""
    import pandas as pd

    scores = pd.read_csv(source)
    keys = ["dataset", "group", "tolerance"]
    expected = {
        "auricle": set(rows()),
        "manual": {Path(w).name for _, w, _ in fp.manual._collect_labeled_wav_files("inputs")},
    }
    for dataset, names in expected.items():
        for tol in (60, 100):
            complete = scores.query("dataset == @dataset and group == 'all' and tolerance == @tol")
            if set(complete.record) != names:
                raise ValueError(f"Incomplete {dataset} results at {tol} ms")
    if set(scores.model) != set(models):
        raise ValueError("Unexpected model names")
    scores["references"] = scores.tp + scores.fn
    paired = scores.groupby([*keys, "record"])
    if not (
        paired.model.nunique().eq(len(models)).all()
        and paired.size().eq(len(models)).all()
        and paired.references.nunique().eq(1).all()
    ):
        raise ValueError("Need one row per model with the same reference count")
    columns = ["tp", "fn", "fp"]
    totals = scores.groupby([*keys, "model"])[columns].sum()
    totals["f1_percent"] = 200 * totals.tp / (2 * totals.tp + totals.fn + totals.fp)
    totals.to_csv(source.with_suffix(".summary.csv"), float_format="%.5f")

    subset = scores.query("dataset == 'auricle' and group == 'exercise' and tolerance == 100")
    people = subset.record.str.rsplit("_", n=1).str[0]
    table = subset.groupby(["model", people])[columns].sum()
    counts = {m: table.loc[m].to_numpy() for m in models}
    base = counts["simplified"]
    eligible = base[:, :2].sum(axis=1) >= 20
    sample = np.random.default_rng(42).integers(len(base), size=(10000, len(base)))

    def f1(a):
        t, n, p = a.T
        return 200 * t / np.maximum(1, 2 * t + n + p)

    for before, after in contrasts or [
        ("simplified", "both"),
        ("simplified", "exercise"),
        ("exercise", "both"),
        ("refit", "acoustic"),
    ]:
        a, b = counts[before], counts[after]
        delta = (f1(b) - f1(a))[eligible]
        pooled = f1(b[sample].sum(axis=1)) - f1(a[sample].sum(axis=1))
        print(
            before,
            "to",
            after,
            "wins/losses/ties",
            (delta > 0).sum(),
            (delta < 0).sum(),
            (delta == 0).sum(),
            "median",
            np.median(delta),
            "pooled 95% CI",
            np.percentile(pooled, [2.5, 97.5]),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "train", "evaluate", "summarize"))
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--models", choices=MODELS, nargs="+", default=MODELS)
    parser.add_argument("--output", type=Path, default=OUT / "results.csv")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.action == "prepare":
        original(args.workers)
        prepare(args.workers)
    elif args.action == "train":
        train(args.workers)
    elif args.action == "summarize":
        summarize(args.output)
    else:
        evaluate(args.workers, args.models, args.output)
