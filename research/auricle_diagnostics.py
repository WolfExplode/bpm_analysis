"""Matched Auricle diagnostics. See research/reports/auricle-comparison.md."""
import argparse
import csv
import json
import multiprocessing as mp
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter1d

from .auricle_motion import crossfit, participant_predictions
from .auricle_summary import event_counts, reference_masks
from benchmarking.bench_scoring import derive_metrics

LAG = 0.047  # Frozen in the original Auricle benchmark.
MODELS = ("production", "simplified")


def near(refs, times, radius=0.1):
    times = np.asarray([-np.inf, *times, np.inf])
    idx = times.searchsorted(refs)
    return np.minimum(times[idx] - refs, refs - times[idx - 1]) <= radius


def evidence(refs, row, model):
    """Partition final misses by the furthest stage with a nearby event."""
    times = np.asarray(row["times"])
    scores = np.asarray(row[model + "_scores"])
    anchors = np.asarray(row[model + "_anchors"])
    final = row["centered"] if model == "simplified" else anchors
    # Decoder adds one to every logit before applying timing costs.
    stage = np.select([near(refs, final), near(refs, anchors), near(refs, times[scores > -1]),
                       near(refs, times)], ["timeline", "centering", "sequence", "weak"], "absent")
    return stage


def diagnostics(job):
    base, row, motion, proxy = job
    for actual, saved in zip(row["production"], base["pred"], strict=True):
        np.testing.assert_allclose(actual, saved, rtol=0, atol=1e-9)
    row["production"] = base["pred"]
    refs, masks, _, live, strict = reference_masks(base, LAG)
    record = row["record"]
    results = []
    ms = (refs * 1000).astype(int)
    keep = (ms < len(live)) & live[np.minimum(ms, len(live) - 1)]
    beats = refs[keep]
    t = ms[keep]
    sec = t // 1000
    noise = np.zeros_like(live)
    for start, end in row["noise"]:
        noise[int(start * 1000):int(end * 1000) + 1] = True
    frame = maximum_filter1d(np.asarray(row["frame"]), 21)
    low = frame[np.minimum(np.rint(beats * 100).astype(int), len(frame) - 1)] < 30
    raw = near(beats, row["raw"])
    has_motion = np.isfinite(motion).all(axis=1) & np.isfinite(proxy)
    indices = np.flatnonzero((sec < len(motion)) & has_motion[np.minimum(sec, len(motion) - 1)])
    features = motion[sec[indices]]
    beat_data = dict(record=np.full(len(indices), record), motion=features[:, 0],
                     audio=features[:, 1], bands=features[:, 1:],
                     proxy=proxy[sec[indices]], noise=noise[t[indices]],
                     exercise=masks["exercise"][t[indices]], rest=masks["rest"][t[indices]],
                     onset=masks["onset"][t[indices]])
    for model in MODELS:
        stage = evidence(beats, row, model)
        for tol in (100, 60):
            counts = event_counts(refs, *row[model], tol / 1000)
            miss = np.isin(t, counts["fn"])
            if tol == 100:
                beat_data[model] = miss[indices]
            for group, mask in masks.items():
                included = mask[t]
                lost = included & miss
                out = dict(record=record, model=model, group=group, tolerance=tol)
                for name, times in counts.items():
                    times = times[(times >= 0) & (times < len(live))]
                    valid = mask[times] & live[times]
                    out[name] = int(valid.sum())
                    out["strict_" + name] = int((valid & strict[times]).sum())
                if tol == 100:
                    for name in ("absent", "weak", "sequence", "centering", "timeline"):
                        out[name] = int((lost & (stage == name)).sum())
                    out.update(no_raw=int((lost & ~raw).sum()), low_frame=int((lost & low).sum()),
                               noise_miss=int((lost & noise[t]).sum()), flagged=int((included & noise[t]).sum()))
                    assert lost.sum() == out["fn"]
                results.append(out)
    return results, beat_data


def jobs(source, traces, directory):
    with source.open() as stream:
        bases = {x["record"]: x for x in map(json.loads, stream)}
    proxy = crossfit(directory)
    if set(bases) != set(proxy):
        raise ValueError("Motion and reference sessions differ")
    with traces.open() as stream:
        for row in map(json.loads, stream):
            key = row["record"]
            yield bases.pop(key), row, np.load(directory / (key + ".npy")), proxy[key]
    if bases:
        raise ValueError(f"Missing sessions: {sorted(bases)}")


def paired_report(rows):
    totals = defaultdict(Counter)
    people = defaultdict(lambda: defaultdict(Counter))
    for row in rows:
        key = row["group"], row["tolerance"], row["model"]
        values = {k: v for k, v in row.items() if isinstance(v, int) and k != "tolerance"}
        totals[key].update(values)
        people[key][row["record"].rsplit("_", 1)[0]].update(values)
    for group in sorted({key[0] for key in totals}):
        print(group)
        for model in MODELS:
            scores = [derive_metrics(totals[group, tol, model])["f1"] for tol in (60, 100)]
            print(model, "F1 (60/100)", *(round(s * 100, 3) for s in scores),
                  dict(totals[group, 100, model]))
        first, second = (people[group, 100, m] for m in MODELS)
        delta = [derive_metrics(second[p])["f1"] - derive_metrics(c)["f1"]
                 for p, c in first.items() if c["tp"] + c["fn"] >= 20]
        if delta:
            print("improved", sum(d > 0 for d in delta), "of", len(delta),
                  "median change (pp)", round(100 * np.median(delta), 3))


def motion_report(beats):
    from sklearn.metrics import roc_auc_score

    participants = np.array([r.rsplit("_", 1)[0] for r in beats["record"]])
    # One prediction per second, evaluated at every reference beat in that second.
    beats["risk"] = participant_predictions(beats["bands"], beats["simplified"], participants)
    for group in ("rest", "exercise", "onset"):
        select = beats[group]
        moving = beats["motion"] >= 10
        print(group, "simplified miss AUC", {
            k: round(roc_auc_score(beats["simplified"][select], beats[k][select]), 4)
            for k in ("audio", "motion", "proxy", "risk")
        })
        within = []
        for p in np.unique(participants[select]):
            idx = select & (participants == p)
            y = beats["simplified"][idx]
            if min(y.sum(), (~y).sum()) >= 10:
                within.append([roc_auc_score(y, beats[k][idx]) for k in ("proxy", "risk")])
        if within:
            print(group, "median within-person motion proxy and risk AUC", len(within),
                  np.median(within, axis=0))
        low, high = np.percentile(beats["risk"][select], [25, 75])
        for subset in (select & (beats["risk"] <= low), select & (beats["risk"] >= high)):
            print("risk quartile", subset.sum(), "misses", beats["simplified"][subset].sum())
        print(group, "motion AUC by beat", {
            k: round(roc_auc_score(moving[select], beats[k][select]), 4) for k in ("audio", "proxy")
        })
        for test in ("motion", "proxy", "noise"):
            flag = beats[test] >= (10 if test == "motion" else 0.5)
            for subset in (select & ~flag, select & flag):
                print(test, "beats", subset.sum(), "misses", *(beats[m][subset].sum() for m in MODELS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("traces", type=Path)
    parser.add_argument("motion", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with mp.Pool(args.workers) as pool:
        results = pool.map(diagnostics, jobs(args.source, args.traces, args.motion))
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0][0][0]))
        writer.writeheader()
        for rows, _ in results:
            writer.writerows(rows)
    paired_report(row for rows, _ in results for row in rows)
    motion_report({k: np.concatenate([b[k] for _, b in results]) for k in results[0][1]})
