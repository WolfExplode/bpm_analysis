"""Benchmark direct acoustic state runs with both shipped and partial-label frame weights."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np

from . import state_baseline as state
from . import unified_check as uc, unified_partial as base, unified_phase as phase, unified_s2 as s2
from .noise_study import fp

OUT = Path("outputs/state_baseline")


def predictions(spec, probs):
    partial = fp.fm.predict_frames(spec, base.load("frames"))
    return {name: state.centers(state.states(q)) for name, q in (("shipped", probs), ("direct", partial))}


def manual(job, predictor=predictions, *, full=False):
    result, inputs = uc.manual_inputs(job[0], include_first=full)
    pred = predictor(inputs) if full else predictor(inputs["spec"], inputs["probs"])
    pred["baseline"] = uc.sounds(result.analysis_data, result.sample_rate)
    return uc.manual_counts(job, pred, s1_only=True)


def cached(path, predictor, full=False):
    with np.load(path) as z:
        d = dict(z)
    noise = [dict(start=a, end=b) for a, b in d["noise"]]
    pred = predictor(d) if full else predictor(d["spec"], d["probs"])
    pred["baseline"] = phase.production(d, noise)
    return d, pred


def circor(job, predictor=predictions, *, full=False):
    path, annotation = job
    d, pred = cached(path, predictor, full)
    spans = fp.circor.load_tsv(annotation)
    np.testing.assert_array_equal(d["labels"], fp.circor.s1_centers(spans))
    return s2.circor_counts(path, d["labels"], np.asarray(fp.circor.s2_centers(spans)), d["windows"], pred)


def public(path, predictor=predictions, *, full=False):
    d, pred = cached(path, predictor, full)
    group = path.parent.name
    groups = ["public", "physionet" if group.startswith("training") else group]
    if group == "training-f":
        groups.append("group_f")
    rows = []
    for name, (first, second) in pred.items():
        for tol in (60, 100):
            counts = fp.counts(d["labels"], first, second, d["windows"], False, tol / 1000)
            rows.extend((g, group + "/" + path.stem, tol, name, *counts) for g in groups)
    return rows


def report(
    temporal=False, embedded=False, rhythm=False, displacement=False, uncertainty=False, varying=False, frozen=False
):
    import pandas as pd
    from . import temporal_states, embedded_states

    output = temporal_states.OUT if temporal else OUT
    models = {"baseline", "direct", "partial"} | (set(temporal_states.DILATIONS) if temporal else {"shipped"})
    if embedded:
        output = embedded_states.OUT
        models = {"baseline", "direct", "partial", "temporal", *embedded_states.MODELS}

    if rhythm:
        from . import rhythm as timing

        output = timing.OUT
        models = {"baseline", "shipped", "independent", "rhythm", "robust"}

    if displacement:
        from . import rhythm as timing

        output = timing.DISPLACEMENT_OUT
        models = {"baseline", "rhythm", "robust", "locked", "offset", "offset_jump"}

    if uncertainty:
        from . import rhythm as timing, uncertainty as study

        output = study.OUT
        models = {"baseline", "offset", "narrow", "adaptive", "locked"}

    if varying:
        from . import uncertainty as study

        output = study.VARYING_OUT
        models = {"baseline", "offset", "narrow", "adaptive", "varying", "matched"}

    if frozen:
        from . import frozen as classifiers, uncertainty as study

        output = classifiers.OUT
        models = {"baseline", "varying", "s1", "phase"}

    keys = ["group", "record", "tolerance"]
    metrics = ["tp", "fn", "fp", "flip"]

    def indexed(rows):
        return rows.set_index(keys + ["model"], verify_integrity=True)[metrics].sort_index()

    parts = []
    for stage in ("manual", "circor", "public"):
        data = pd.read_csv(output / f"{stage}.csv")
        if frozen:
            prior = pd.read_csv(study.VARYING_OUT / f"{stage}.csv")
            pd.testing.assert_frame_equal(
                indexed(prior[prior.model == "varying"]), indexed(data[data.model == "varying"])
            )
        elif varying:
            prior = pd.read_csv(study.OUT / f"{stage}.csv")
            data = pd.concat([data, prior[prior.model != "baseline"]], ignore_index=True)
        elif uncertainty:
            prior = pd.read_csv(timing.DISPLACEMENT_OUT / f"{stage}.csv")
            pd.testing.assert_frame_equal(
                indexed(prior[prior.model == "offset"]), indexed(data[data.model == "offset"])
            )
            data = pd.concat([data, prior[prior.model == "locked"]], ignore_index=True)
        elif displacement:
            prior = pd.read_csv(timing.OUT / f"{stage}.csv")
            controls = prior[prior.model.isin(["rhythm", "robust"])]
            data = pd.concat([data, controls], ignore_index=True)
        elif rhythm:
            bare = pd.read_csv(OUT / f"{stage}.csv")
            pd.testing.assert_frame_equal(
                indexed(bare[bare.model == "shipped"]), indexed(data[data.model == "shipped"])
            )
        elif embedded:
            prior = pd.read_csv(temporal_states.OUT / f"{stage}.csv")
            pd.testing.assert_frame_equal(
                indexed(prior[prior.model == "temporal"]), indexed(data[data.model == "temporal"])
            )
            data = pd.concat([data, prior[prior.model == "direct"]], ignore_index=True)
        elif temporal:
            bare = pd.read_csv(OUT / f"{stage}.csv")
            pd.testing.assert_frame_equal(indexed(bare[bare.model == "direct"]), indexed(data[data.model == "direct"]))
        old = pd.read_csv(base.OUT / f"{stage}.csv")
        pd.testing.assert_frame_equal(indexed(old[old.model == "baseline"]), indexed(data[data.model == "baseline"]))
        if not (rhythm or displacement or uncertainty or varying or frozen):
            data = pd.concat([data, old[old.model == "partial"]], ignore_index=True)
        indexed(data)
        if set(data.model) != models or not (data.groupby(keys).size() == len(models)).all():
            raise ValueError("Incomplete comparisons")
        if stage == "public":
            duplicate = data[data.group == "circor"].copy()
            duplicate["record"] = duplicate.record.str.split("/").str[-1]
            pd.testing.assert_frame_equal(indexed(duplicate), indexed(parts[1][parts[1].group == "circor"]))
            data = data[data.group != "circor"]
        parts.append(data)
    data = pd.concat(parts, ignore_index=True)
    data["errors"] = data.fn + data.fp
    totals = data.groupby(["group", "tolerance", "model"])[metrics + ["errors"]].sum()
    totals["f1"] = 2 * totals.tp / (2 * totals.tp + totals.errors)
    stem = "embedded-states" if embedded else "temporal-states" if temporal else "state-baseline"
    if rhythm:
        stem = "rhythm"
    if displacement:
        stem = "displacement"
    if uncertainty:
        stem = "uncertainty"
        adaptive = data[(data.model == "adaptive") & (data.tolerance == 100)]
        print(adaptive.groupby("group").scale_ms.quantile([0.1, 0.5, 0.9]).unstack())
    if varying:
        stem = "varying"
    if frozen:
        stem = "frozen"
    totals.to_csv(f"research/reports/{stem}.csv")
    print(totals.errors.unstack().to_string())
    for group in ("outside", "irregular", "tempo", "circor", "circor_s2", "circor_phase"):
        rows = data[(data.group == group) & (data.tolerance == 100)]
        scores = rows.pivot(index="record", columns="model", values="flip" if group == "circor_phase" else "errors")
        if group.startswith("circor"):
            scores = scores.groupby(scores.index.str.split("_").str[0]).sum()
        draws = np.random.default_rng(42).integers(len(scores), size=(10000, len(scores)))
        comparisons = (
            [("temporal", control) for control in ("baseline", "direct", "local", "partial")]
            if temporal
            else [("direct", "baseline"), ("shipped", "baseline")]
        )
        if embedded:
            comparisons = [("embedded", c) for c in ("baseline", "temporal", "masked", "partial")]
        if rhythm:
            comparisons = [("robust", c) for c in ("baseline", "shipped", "independent", "rhythm")]
        if displacement:
            comparisons = [("offset", c) for c in ("baseline", "rhythm", "locked", "offset_jump")]
        if uncertainty:
            comparisons = [("adaptive", c) for c in ("baseline", "offset", "narrow", "locked")]
        if varying:
            comparisons = [("varying", c) for c in ("baseline", "offset", "narrow", "adaptive", "matched")]
        if frozen:
            comparisons = [
                ("s1", "varying"),
                ("phase", "s1"),
                ("phase", "varying"),
                ("phase", "baseline"),
                ("s1", "baseline"),
            ]
        for model, control in comparisons:
            delta = (scores[model] - scores[control]).to_numpy()
            print(
                group,
                model,
                control,
                len(scores),
                delta.sum(),
                (delta < 0).sum(),
                (delta > 0).sum(),
                np.percentile(delta[draws].sum(axis=1), [2.5, 97.5]),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("manual", "circor", "public", "report"))
    parser.add_argument("--workers", type=int, default=8)
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--temporal", action="store_true")
    variant.add_argument("--embedded", action="store_true")
    variant.add_argument("--rhythm", action="store_true")
    variant.add_argument("--displacement", action="store_true")
    variant.add_argument("--uncertainty", action="store_true")
    variant.add_argument("--varying", action="store_true")
    variant.add_argument("--frozen", action="store_true")
    args = parser.parse_args()
    if args.uncertainty or args.varying:
        from . import uncertainty

        output = uncertainty.VARYING_OUT if args.varying else uncertainty.OUT
        benchmark = uncertainty.varying_benchmark if args.varying else uncertainty.benchmark
        output.mkdir(parents=True, exist_ok=True)
        if args.stage == "report":
            report(uncertainty=args.uncertainty, varying=args.varying)
            return
        worker = partial(benchmark, worker={"manual": manual, "public": public, "circor": circor}[args.stage])
        options = dict(output=output, worker=worker, extra_columns=("scale_ms",))
        if args.stage == "circor":
            s2.evaluate_circor(args.workers, **options)
        else:
            uc.evaluate(args.stage, args.workers, **options)
        return
    from . import temporal_states, embedded_states

    output = temporal_states.OUT if args.temporal else OUT
    predictor = temporal_states.predictions if args.temporal else predictions
    if args.embedded:
        output, predictor = embedded_states.OUT, embedded_states.predictions
    if args.rhythm:
        from . import rhythm

        output, predictor = rhythm.OUT, rhythm.predictions
    if args.displacement:
        from . import rhythm

        output, predictor = rhythm.DISPLACEMENT_OUT, rhythm.displacement_predictions
    if args.frozen:
        from . import frozen

        output, predictor = frozen.OUT, frozen.predictions
    output.mkdir(parents=True, exist_ok=True)
    if args.stage == "circor":
        s2.evaluate_circor(args.workers, output, partial(circor, predictor=predictor, full=args.frozen))
    elif args.stage == "report":
        report(
            temporal=args.temporal,
            embedded=args.embedded,
            rhythm=args.rhythm,
            displacement=args.displacement,
            frozen=args.frozen,
        )
    else:
        worker = partial(manual if args.stage == "manual" else public, predictor=predictor, full=args.frozen)
        uc.evaluate(args.stage, args.workers, output=output, worker=worker)


if __name__ == "__main__":
    main()
