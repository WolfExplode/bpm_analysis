"""Simplify S1 evidence while keeping the production sequence decoder and correction."""

import argparse
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np

from pcg.engine import frame_model as fm, sound_classifier as sc
from .legacy_delay import with_delay
from . import bench_states, miss_audit, unified_check as uc, unified_phase as phase, unified_s2 as s2

OUT = Path("outputs/simple_scores_verified")


def predictions(d):
    noise = [dict(start=a, end=b) for a, b in d["noise"]]
    with patch.object(sc, "recording_evidence", with_delay):
        results = {"legacy": phase.production(d, noise)}
    with patch.object(sc, "recording_evidence", return_value=0):
        results["frame"] = phase.production(d, noise)

    def linear(peaks, env, sr, seeds, probs, spec, weight, clip):
        times = peaks / sr
        evidence = fm.peak_features(times, probs)
        base = sc.classify_sounds(peaks, env, sr, seeds, probs, evidence)
        frame = 2 * evidence[:, 0] - 1
        bonus = 2 * frame if model == "direct" else frame + fm.recording_evidence(times, spec, probs)
        return sc._combine_phase_scores(times, spec, evidence, base + bonus)

    with patch.object(sc, "score_s1_candidates", linear):
        for model in ("linear", "direct"):
            results[model] = phase.production(d, noise)
    return results


def manual(job):
    wav, ref, fitted = job
    with np.load(Path("outputs/s1_study/manual") / (wav.name + ".npz")) as z:
        d = dict(z)
    pred = predictions(d)
    pred["baseline"] = phase.production(d, [dict(start=a, end=b) for a, b in d["noise"]])
    if not fitted:
        np.savez(OUT / (wav.name + ".npz"), **{k: v[0] for k, v in pred.items()})
    return uc.manual_counts(job, pred, s1_only=True)


def report():
    import pandas as pd

    parts = []
    keys = ["group", "record", "tolerance"]
    metrics = ["tp", "fn", "fp", "flip"]
    for stage in ("manual", "public", "circor"):
        data = pd.read_csv(OUT / f"{stage}.csv")
        old = pd.read_csv(Path("outputs/frozen") / f"{stage}.csv")
        expected = old[old.model == "baseline"].set_index(keys, verify_integrity=True)[metrics].sort_index()
        for name in ("legacy", "baseline", "linear", "direct", "frame"):
            actual = data[data.model == name].set_index(keys, verify_integrity=True)[metrics].sort_index()
            pd.testing.assert_index_equal(actual.index, expected.index)
            if name == "legacy":
                pd.testing.assert_frame_equal(actual, expected)
        if stage == "public":
            data = data[data.group != "circor"]
        parts.append(data)
    data = pd.concat(parts)
    data["errors"] = data.fn + data.fp
    totals = data.groupby(["group", "tolerance", "model"])[metrics + ["errors"]].sum()
    totals.to_csv("research/reports/simple-scores.csv")
    print(totals.errors.unstack())
    for group in ("outside", "public", "circor_s2"):
        rows = data[(data.group == group) & (data.tolerance == 100)]
        counts = rows.pivot(index="record", columns="model", values="errors")
        delta = counts.baseline - counts.legacy
        print(group, "improved", (delta < 0).sum(), "worse", (delta > 0).sum())

    missed = recovered = identical = 0
    for idx, wav, ref in miss_audit.jobs():
        refs, _ = miss_audit.fp.references(ref)
        with np.load(miss_audit.OUT / f"{idx}.npz") as trace, np.load(OUT / (wav.name + ".npz")) as pred:
            np.testing.assert_array_equal(trace["refs"], refs)
            np.testing.assert_array_equal(trace["baseline"], pred["legacy"])
            identical += int(np.array_equal(pred["baseline"], pred["legacy"]))
            lost = np.isnan(miss_audit.matches(refs, trace["phase"]))
            missed += lost.sum()
            recovered += np.isfinite(miss_audit.matches(refs, pred["baseline"])[lost]).sum()
    print("Identical local S1 timelines", identical, "recovered", recovered, "of", missed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["manual", "public", "circor", "report"])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "circor":
        s2.evaluate_circor(9, OUT, partial(bench_states.circor, predictor=predictions, full=True))
    elif args.stage == "report":
        report()
    else:
        worker = manual if args.stage == "manual" else partial(bench_states.public, predictor=predictions, full=True)
        uc.evaluate(args.stage, 9, output=OUT, worker=worker)
