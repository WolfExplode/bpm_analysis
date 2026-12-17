"""Rebuild preliminary decisions from audio and compare with the S1 study's original seeds."""

import logging
import multiprocessing as mp
from pathlib import Path

import numpy as np

from . import cache_s1_study as cache, unified_phase as phase, unified_check as uc, unified_s2 as s2
from .noise_study import fp

OUT = Path("outputs/preliminary")


def replay(job, *, previous=None):
    group, wav, ref, fitted = job
    p = cache.DEFAULT_PARAMS.copy()
    hint = cache.manual._extract_start_bpm(wav.name) if group == "manual" else None
    band, sr, floor, troughs, _, clean, _ = cache.run.preprocess_audio(str(wav), p, None)
    env = clean if clean is not None else band
    with np.load(cache.CACHE / group / (wav.name + ".npz")) as z:
        d = dict(z)
    np.testing.assert_array_equal(env, d["env"], err_msg=wav.name)
    noise = [dict(start=a, end=b) for a, b in d["noise"]]
    original = phase.production(d, noise, params=previous)
    results = []
    predictions = {"baseline": original}
    variants = {"simplified": p}
    if previous is None:
        variants["no_forward"] = dict(p, forward_look_max_penalty=0.0)
    for name, params in variants.items():
        bpm, peak, recovery, anchor, curve, seed, candidates = cache.run._run_pass1(
            env, sr, params, floor, troughs, hint
        )
        classifier = cache.run.PeakClassifier(env, sr, params, bpm, floor, troughs, peak, recovery, curve, candidates)
        first, raw, data = classifier.classify_peaks()
        np.testing.assert_array_equal(raw, d["raw"])
        pairs = np.asarray(data.get("s1_s2_pairs", []))
        same = [
            np.array_equal(d[key], value)
            for key, value in (
                ("anchor", anchor),
                ("anchor_pairs", seed.get("s1_s2_pairs", [])),
                ("first", first),
                ("pairs", pairs),
            )
        ]
        pred = phase.production(dict(d, first=first, pairs=pairs), noise)
        same.extend(np.array_equal(a, b) for a, b in zip(original, pred))
        predictions[name] = pred
        results.append((group, wav.name, name, *same))
    return results, score(job, d, predictions)


def score(job, d, predictions):
    group, wav, ref, fitted = job
    if group == "manual":
        rows = uc.manual_counts((wav, ref, fitted), predictions, s1_only=True)
    else:
        rows = [
            (
                "public",
                group + "/" + wav.name,
                tol,
                name,
                *fp.counts(d["labels"], first, second, d["windows"], False, tol / 1000),
            )
            for name, (first, second) in predictions.items()
            for tol in (60, 100)
        ]
        if group == "circor":
            spans = cache.circor.load_tsv(ref)
            np.testing.assert_array_equal(d["labels"], cache.circor.s1_centers(spans))
            second = np.asarray(cache.circor.s2_centers(spans))
            rows.extend(s2.circor_counts(Path(wav.name + ".npz"), d["labels"], second, d["windows"], predictions))
    return rows


def report(output=OUT):
    import pandas as pd

    checks = pd.read_csv(output / "checks.csv")
    metrics = ["anchor", "anchor_pairs", "first", "pairs", "s1", "s2"]
    print((~checks[metrics]).groupby(checks.model).sum())
    if not checks.loc[checks.model == "simplified", metrics].all().all():
        raise ValueError("Simplification changed preliminary or final predictions")

    rows = pd.read_csv(output / "scores.csv")
    previous = Path("outputs/decoder_check")
    public = pd.read_csv(previous / "public.csv")
    prior = pd.concat(
        [pd.read_csv(previous / "manual.csv"), public[public.group == "public"], pd.read_csv(previous / "circor.csv")]
    )
    keys = ["group", "record", "tolerance"]

    def indexed(data):
        return data.drop(columns="model").set_index(keys, verify_integrity=True).sort_index()

    expected = indexed(prior)
    for name in rows.model.unique():
        current = indexed(rows[rows.model == name])
        if name == "no_forward":
            pd.testing.assert_index_equal(current.index, expected.index)
        else:
            pd.testing.assert_frame_equal(current, expected)
    rows["errors"] = rows.fn + rows.fp
    totals = rows.groupby(["group", "tolerance", "model"])[["tp", "fn", "fp", "flip", "errors"]].sum()
    print(totals.errors.unstack())
    totals.to_csv(f"research/reports/{output.name}.csv")


if __name__ == "__main__":
    import csv

    import argparse
    import json
    from functools import partial
    from pcg.engine.config import param

    parser = argparse.ArgumentParser()
    parser.add_argument("--previous-defaults", type=Path, help="JSON snapshot before sharing parameters")
    parser.add_argument("--output", type=Path, help="Directory for checks and scores. Its name also identifies the report.")
    args = parser.parse_args()
    worker = replay
    output = OUT
    if args.previous_defaults:
        previous = json.loads(args.previous_defaults.read_text(encoding="utf-8-sig"))
        for key, value in previous.items():
            if param(cache.DEFAULT_PARAMS, key) != value:
                raise ValueError(f"Changed default for {key}")
        output = Path("outputs/shared-params")
        worker = partial(replay, previous=previous)
    output = args.output or output
    output.mkdir(exist_ok=True, parents=True)
    fitted = {p.stem for p in uc.manual_training()}
    jobs = [
        (g, w, ref, w.name in fitted)
        for g, w, ref in cache.recordings()
        if g != "fit" and (cache.CACHE / g / (w.name + ".npz")).exists()
    ]
    jobs.sort(key=lambda j: j[0] != "manual")
    with (
        (output / "scores.csv").open("w", encoding="utf8", newline="") as scores,
        mp.Pool(12, initializer=logging.disable, initargs=(logging.WARNING,)) as pool,
        (output / "checks.csv").open("w", encoding="utf8", newline="") as f,
    ):
        counts = csv.writer(scores)
        counts.writerow("group record tolerance model tp fn fp flip".split())
        writer = csv.writer(f)
        writer.writerow("group record model anchor anchor_pairs first pairs s1 s2".split())
        for i, (rows, metrics) in enumerate(pool.imap_unordered(worker, jobs), 1):
            writer.writerows(rows)
            counts.writerows(metrics)
            if i % 100 == 0:
                print(i, flush=True)
                f.flush()
    report(output)
