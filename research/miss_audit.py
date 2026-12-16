"""Event-level audit of the frozen experiment on checked S1 labels only."""

import argparse
import json
import logging
import multiprocessing as mp
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from pcg.engine import correction
from . import frozen, rhythm, uncertainty, unified_check as uc
from .noise_study import fp

OUT = Path("outputs/miss_audit")
TOL = 0.100


def trace(job):
    idx, wav, ref = job
    data = {}
    curves = correction._phase_curves
    classify = fp.sc.apply_s1_classifier
    decoder = fp.sc._decode_cycles

    def capture_curves(bounds, sr, *args):
        centers = uc.sounds({"pass3_state_boundaries": bounds}, sr)[0]
        data.setdefault("painted", centers)
        return curves(bounds, sr, *args)

    def capture_selected(*args, **kwargs):
        selected = classify(*args, **kwargs)
        data["selected"] = np.asarray(selected) / args[2]
        return selected

    def capture_scores(times, scores, **kwargs):
        data.update(prod_times=times, prod_scores=scores)
        return decoder(times, scores, **kwargs)

    with (
        patch.object(correction, "_phase_curves", capture_curves),
        patch.object(fp.sc, "apply_s1_classifier", capture_selected),
        patch.object(fp.sc, "_decode_cycles", capture_scores),
    ):
        result, d = uc.manual_inputs(wav, include_first=True)

    sr = int(d["sr"])
    refs, windows = fp.references(ref)
    probs = d["probs"]
    first, second = uc.sounds(result.analysis_data, sr)
    data.update(
        record=wav.name,
        refs=refs,
        windows=windows,
        raw=d["raw"] / sr,
        early=d["first"] / sr,
        baseline=first,
        baseline_second=second,
    )
    times, s1, phase = frozen.candidate_scores(d["raw"], d["env"], sr, d["first"], probs, d["spec"])
    np.testing.assert_array_equal(times, data["prod_times"])
    np.testing.assert_array_equal(times[decoder(times, data["prod_scores"])], data["selected"])
    data.update(
        s1_scores=s1,
        phase_scores=phase,
        bare_phase=times[decoder(times, phase)],
        bare_s1=times[decoder(times, s1)],
        positive=times[data["prod_scores"] > 0],
    )
    evidence = fp.fm.peak_features(times, probs)
    boost = np.clip(np.log(np.clip(evidence[:, 0], 0.001, 0.999) / (1 - np.clip(evidence[:, 0], 0.001, 0.999))), -1, 1)
    template = fp.fm.recording_evidence(times, d["spec"], probs)
    for name, bonus in (("no_template", boost), ("no_boost", template)):
        scores = fp.sc._combine_phase_scores(times, d["spec"], evidence, s1 + bonus)
        data[name] = times[decoder(times, scores)]
    data["boost"], data["template"] = boost, template
    _, initial = rhythm.decode_offsets(probs)
    curve = uncertainty.varying_curve(probs, initial)
    costs = uncertainty.penalties(curve[:, None])
    data.update(curve=curve, cnn=probs)
    for name, q in (
        ("varying", probs),
        ("s1", frozen.fuse(probs, times, s1)),
        ("phase", frozen.fuse(probs, times, phase)),
    ):
        (data[name], data[name + "_second"]), path = rhythm.decode_offsets(q, penalties=costs)
        data[name + "_grid"] = rhythm.acoustic_scores(q)
    data["path"] = path
    data["free"] = rhythm.decode_offsets(q, penalties=costs, jump_cost=0)[0][0]
    np.savez(OUT / f"{idx}.npz", **data)
    return wav.name


def jobs():
    fitted = {p.stem for p in uc.manual_training()}
    files = [
        (Path(w), ref) for _, w, ref in fp.manual._collect_labeled_wav_files("inputs") if Path(w).name not in fitted
    ]
    return [(i, w, ref) for i, (w, ref) in enumerate(sorted(files))]


REPLAYS = (
    "unchanged",
    "no_bonus",
    "no_frame_bonus",
    "no_recording_bonus",
    "no_seed_features",
    "no_pairs",
    "no_seed_or_pairs",
)


def replay(job):
    """Remove one input at a time, retaining production's pairing and final correction."""
    idx, wav, _ = job
    with np.load(OUT / f"{idx}.npz") as z:
        trace_data = dict(z)
    with np.load(Path("outputs/s1_study/manual") / (wav.name + ".npz")) as z:
        d = dict(z)
    sr, raw, env, probs, spec = int(d["sr"]), d["raw"], d["env"], d["probs"], d["spec"]
    first, pairs = d["first"], d["pairs"].tolist()
    for k, x in (("cnn", probs), ("early", first / sr), ("raw", raw / sr)):
        np.testing.assert_array_equal(trace_data[k], x)
    noise = [dict(start=a, end=b) for a, b in d["noise"]]
    p = fp.DEFAULT_PARAMS
    times = trace_data["prod_times"]
    evidence = fp.fm.peak_features(times, probs)

    def combine(bonus):
        return fp.sc._combine_phase_scores(times, spec, evidence, trace_data["s1_scores"] + bonus)

    scores = dict(
        no_bonus=trace_data["phase_scores"],
        no_frame_bonus=combine(trace_data["template"]),
        no_recording_bonus=combine(trace_data["boost"]),
    )
    results = {}
    original = fp.sc.score_s1_candidates
    for name in REPLAYS:

        def score(peaks, envelope, sample_rate, seeds, *args):
            np.testing.assert_array_equal(peaks / sample_rate, times)
            if name in scores:
                return scores[name]
            if name in ("no_seed_features", "no_seed_or_pairs"):
                seeds = seeds[:0]
            return original(peaks, envelope, sample_rate, seeds, *args)

        with patch.object(fp.sc, "score_s1_candidates", score):
            selected, new_pairs, *_ = fp.sc.refine_s1_candidates(
                raw,
                env,
                sr,
                first,
                pairs,
                probs,
                p["s1_frame_candidate_threshold"],
                p["s1_frame_evidence_weight"],
                p["s1_frame_evidence_clip"],
                spec,
            )
        if name in ("no_pairs", "no_seed_or_pairs"):
            new_pairs = []
        results[name] = uc.timeline(selected, new_pairs, raw, env, sr, noise)[0]
    np.testing.assert_array_equal(results["unchanged"], trace_data["baseline"])
    np.savez(OUT / f"replay{idx}.npz", **results)


def batch(worker):
    with mp.Pool(9, initializer=logging.disable, initargs=(logging.WARNING,)) as pool:
        for i, _ in enumerate(pool.imap_unordered(worker, jobs()), 1):
            print(i, flush=True)


STAGES = (
    "varying",
    "s1",
    "phase",
    "free",
    "early",
    "positive",
    "bare_s1",
    "bare_phase",
    "no_template",
    "no_boost",
    "selected",
    "painted",
    "baseline",
)


def matches(refs, predictions):
    """Manual benchmark ordering, closest unused prediction, earliest on ties."""
    used = np.zeros(len(predictions), bool)
    hits = np.full(len(refs), np.nan)
    for i, t in enumerate(refs):
        lo, hi = predictions.searchsorted([t - TOL - 1e-10, t + TOL + 1e-10])
        candidates = (j for j in range(lo, hi) if not used[j] and abs(predictions[j] - t) <= TOL)
        best = min(candidates, key=lambda j: abs(predictions[j] - t), default=None)
        if best is not None:
            used[best] = True
            hits[i] = predictions[best]
    return hits


def reason(hit, peak, original, collision):
    if collision:
        return "One prediction shared by two references"
    if hit["s1"]:
        return "Removing phase restores S1"
    if hit["varying"]:
        return "CNN alone restores S1"
    if hit["free"]:
        return "Removing timing continuity restores S1"
    if peak <= rhythm.MISSING:
        if original > rhythm.MISSING:
            return "Fusion blocks all positions"
        return "CNN and fusion both below cutoff"
    if peak <= 0:
        return "Only weak grid evidence"
    return "Positive grid evidence skipped"


def recovery(hit):
    if not hit["baseline"]:
        return "Both missed"
    if not hit["painted"]:
        return "Noise repair"
    if not hit["selected"]:
        return "Boundary centering"
    if not hit["early"]:
        return "Added by candidate decoder"
    return "Already in preliminary picks"


def nearest(a, t):
    return a[np.argmin(abs(a - t))] if len(a) else np.nan


def audit(d, expected):
    refs = d["refs"]
    name = str(d["record"])
    hits = {k: matches(refs, d[k]) for k in STAGES + REPLAYS}
    rows, totals = [], []
    for k, found in hits.items():
        counts = fp.counts(refs, d[k], d.get(k + "_second", np.empty(0)), d["windows"], True, TOL)
        assert np.isnan(found).sum() == counts[1]
        if k in ("varying", "s1", "phase", "baseline"):
            np.testing.assert_array_equal(counts, expected.loc[(name, k)].values)
        totals.append(
            dict(
                record=name,
                stage=k,
                misses=counts[1],
                extras=counts[2],
                recovered=np.sum(np.isnan(hits["phase"]) & np.isfinite(found)),
                lost=np.sum(np.isfinite(hits["phase"]) & np.isnan(found)),
            )
        )
    path = d["path"]
    latent = path[:, 0] + path[:, 3]
    grid = np.arange(len(d["phase_grid"])) * rhythm.STEP
    frames = np.arange(len(d["cnn"])) / fp.fm.FRAME_RATE
    for i in np.flatnonzero(np.isnan(hits["phase"])):
        t = refs[i]
        hit = {k: np.isfinite(v[i]) for k, v in hits.items()}
        window = np.flatnonzero(abs(grid - t) <= TOL)
        peaks = {k: d[k + "_grid"][window, 0].max() for k in ("varying", "s1", "phase")}
        j = np.argmin(abs(latent - t))
        p = np.argmin(abs(d["prod_times"] - t))
        candidates = np.flatnonzero(abs(d["prod_times"] - t) <= TOL)
        if hit["selected"]:
            p = np.argmin(abs(d["prod_times"] - hits["selected"][i]))
        elif len(candidates):
            p = candidates[d["prod_scores"][candidates].argmax()]
        rows.append(
            dict(
                record=name,
                s1_sec=t,
                reason=reason(hit, peaks["phase"], peaks["varying"], np.any(abs(d["phase"] - t) <= TOL)),
                production=recovery(hit),
                cnn_max=d["cnn"][abs(frames - t) <= TOL, 1].max(),
                **{k + "_max_log_odds": v for k, v in peaks.items()},
                latent_s1=latent[j],
                nominal_s1=path[j, 0],
                period=path[j, 1],
                displacement=path[j, 3],
                nearest_output_s1=nearest(d["phase"], t),
                nearest_output_s2=nearest(d["phase_second"], t),
                candidate=d["prod_times"][p],
                raw_candidate=d["prod_times"][p] in d["raw"],
                **{k: d[k][p] for k in ("s1_scores", "phase_scores", "boost", "template", "prod_scores")},
                **{k + "_hit": v[i] for k, v in hits.items() if k != "phase"},
            )
        )
    return rows, totals


def report():
    expected = pd.read_csv(frozen.OUT / "manual.csv")
    expected = expected[(expected.group == "outside") & (expected.tolerance == 100)]
    expected = expected.set_index(["record", "model"])[["tp", "fn", "fp", "flip"]].sort_index()
    rows, totals, plots = [], [], []
    for idx, wav, ref in jobs():
        with np.load(OUT / f"{idx}.npz") as z:
            d = dict(z)
        with np.load(OUT / f"replay{idx}.npz") as z:
            d.update(dict(z))
        assert str(d["record"]) == wav.name
        for key, values in zip(("refs", "windows"), fp.references(ref)):
            np.testing.assert_array_equal(d[key], values)
        events, stages = audit(d, expected)
        for event in events:
            t = event["s1_sec"]
            left = max(0, round((t - 1.5) / rhythm.STEP))
            right = round((t + 1.5) / rhythm.STEP)
            plot = dict(start=left * rhythm.STEP)
            for k in ("varying", "s1", "phase"):
                plot[k + "_curve"] = d[k + "_grid"][left:right, 0].round(3).tolist()
            for k in ("refs", "phase", "phase_second", "early", "selected", "baseline"):
                plot[k] = d[k][abs(d[k] - t) <= 1.5].round(5).tolist()
            plots.append(plot)
        rows.extend(events)
        totals.extend(stages)
    events = pd.DataFrame(rows)
    stages = pd.DataFrame(totals)
    assert set(stages.record) == set(expected.index.get_level_values(0))
    assert len(events) == 419
    events.to_csv(OUT / "events.csv", index=False, float_format="%.8f", encoding="utf-8-sig")
    stages.to_csv(OUT / "stages.csv", index=False, encoding="utf-8-sig")
    summary = pd.crosstab(events.reason, events.production, margins=True)
    print(summary.to_string())
    print(stages.groupby("stage").sum(numeric_only=True).to_string())
    summary.to_csv("research/reports/miss-audit.csv")
    stages.groupby("stage").sum(numeric_only=True).to_csv("research/reports/miss-stages.csv")
    payload = json.dumps([json.loads(events.to_json(orient="records")), plots], ensure_ascii=False)
    template = Path(__file__).with_name("miss_review.html").read_text(encoding="utf8")
    (OUT / "review.html").write_text(template.replace("/*DATA*/", payload.replace("<", r"\u003c")), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if args.collect:
        OUT.mkdir(parents=True, exist_ok=True)
        batch(trace)
    if args.collect or args.replay:
        batch(replay)
    report()
