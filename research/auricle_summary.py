"""Pool ECG-referenced Auricle results, matching before filtering by activity."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from benchmarking.bench_scoring import _greedy_match, derive_metrics
from .local_s1_groups import transition_windows


def accepted(window, check):
    if not window["valid"]:
        return False
    r = window["r"]
    _, used = _greedy_match(r, check, 0.060)
    return 2 * sum(used) >= 0.90 * (len(r) + len(check)) and max(np.diff(r)) < 2


def intervals(mask):
    edges = np.flatnonzero(np.diff(mask, prepend=False, append=False))
    return [(a / 1000, (b - 1) / 1000) for a, b in edges.reshape(-1, 2)]


def activity_masks(length, activity):
    codes = np.full(length, 9, dtype=np.int8)
    onset = np.zeros(length, dtype=bool)
    recovery = np.zeros_like(onset)
    before = np.zeros_like(onset)
    for i, (start, code) in enumerate(activity):
        end = activity[i + 1][0] if i + 1 < len(activity) else length
        codes[start:end] = code
        if code == 3:
            onset[start:min(end, start + 15000)] = True
            if i and activity[i - 1][1] == 0:
                before[max(activity[i - 1][0], start - 15000):start] = True
        if code == 0 and i and activity[i - 1][1] == 3:
            recovery[start:min(end, start + 15000)] = True
    return dict(rest=codes == 0, exercise=codes == 3, pre_exercise=before, onset=onset,
                sustained=(codes == 3) & ~onset, recovery=recovery)


def event_counts(refs, pred, s2, tol):
    """Return event times in ms. Assign matched pairs to the reference time."""
    matched, used = _greedy_match(refs.tolist(), pred, tol)
    hit = np.array([m is not None for m in matched], dtype=bool)
    miss = refs[~hit]
    sounds = np.asarray([-np.inf, *sorted(s2), np.inf])
    i = np.searchsorted(sounds, miss)
    flip = np.minimum(sounds[i] - miss, miss - sounds[i - 1]) <= tol
    events = dict(tp=refs[hit], fn=miss, fp=np.asarray(pred)[~np.asarray(used, dtype=bool)],
                  flip=miss[flip])
    return {k: np.floor(v * 1000).astype(int) for k, v in events.items()}


def reference_masks(row, lag):
    length = row["length"]
    valid = np.zeros(length, dtype=bool)
    strict = np.zeros_like(valid)
    beats = []
    for window, check in zip(row["windows"], row["check"], strict=True):
        if accepted(window, check):
            area = slice(window["start"], window["end"])
            valid[area] = True
            strict[area] = window["bad"] == 0
            beats.extend(window["r"])
    refs = np.asarray(beats) + lag
    for start, end in intervals(valid):
        left, right = round(start * 1000), round(end * 1000) + 1
        valid[left:left + 500] = False
        valid[right - 500:right] = False
    live = valid.copy()
    for sec in row["flat"]:
        live[sec * 1000:(sec + 1) * 1000] = False
    tempo = np.zeros_like(valid)
    for a, b in transition_windows(refs, intervals(valid)):
        tempo[int(a * 1000):int(b * 1000) + 1] = True
    masks = activity_masks(length, row["activity"])
    masks.update(all=np.ones_like(valid), tempo=tempo,
                 exercise_tempo=masks["exercise"] & tempo,
                 exercise_other=masks["exercise"] & ~tempo,
                 rest_tempo=masks["rest"] & tempo,
                 rest_other=masks["rest"] & ~tempo)
    return refs, masks, valid, live, strict


def session(row, lag):
    length = row["length"]
    refs, masks, valid, live, strict = reference_masks(row, lag)
    counts = {ms: event_counts(refs, *row["pred"], ms / 1000) for ms in (60, 100)}
    for group, mask in masks.items():
        out = dict(record=row["record"], group=group, total_ms=int(mask.sum()),
                   ecg_ms=int((mask & valid).sum()), scored_ms=int((mask & live).sum()))
        for key, selection in (("60", live), ("100", live), ("raw", valid), ("strict", live & strict)):
            selected = mask & selection
            for name, times in counts[60 if key == "60" else 100].items():
                t = times[(times >= 0) & (times < length)]
                out[f"{name}_{key}"] = int(selected[t].sum())
        yield out


def participant_deltas(first, second, minimum=20):
    """Compare the same participants after pooling their sessions within each condition."""
    def f1(c):
        return derive_metrics({k: c[f"{k}_100"] for k in ("tp", "fn", "fp")})["f1"]

    return np.array([100 * (f1(second[p]) - f1(first[p]))
                     for p in sorted(first.keys() & second.keys())
                     if all(group[p]["tp_100"] + group[p]["fn_100"] >= minimum
                            for group in (first, second))])


def summarize(rows, output):
    lags = [w["lag"] for row in rows for w, check in zip(row["windows"], row["check"], strict=True)
            if accepted(w, check) and w["lag"] is not None]
    if not lags:
        raise ValueError("No valid lag estimates")
    lag = float(np.median(lags))
    print(f"R to S1 lag {lag * 1000:g} ms from {len(lags)} windows")
    totals = defaultdict(Counter)
    people = defaultdict(lambda: defaultdict(Counter))
    with output.open("w", newline="", encoding="utf8") as stream:
        writer = None
        for row in sorted(rows, key=lambda x: x["record"]):
            for result in session(row, lag):
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(result))
                    writer.writeheader()
                writer.writerow(result)
                values = {k: v for k, v in result.items() if isinstance(v, int)}
                group = result["group"]
                totals[group].update(values)
                people[group][row["record"].rsplit("_", 1)[0]].update(values)
    for group, c in totals.items():
        metrics = [derive_metrics({k: c[f"{k}_{suffix}"] for k in ("tp", "fn", "fp")})
                   for suffix in ("60", "100", "raw", "strict")]
        print(group, "hours", round(c["scored_ms"] / 3600000, 2),
              "refs", c["tp_100"] + c["fn_100"], "FN", c["fn_100"], "FP", c["fp_100"],
              "F1 (60/100/including flat/strict)", *(round(100 * m["f1"], 2) for m in metrics))
    for first, second in (("rest", "exercise"), ("pre_exercise", "onset"),
                          ("onset", "sustained"), ("onset", "recovery"),
                          ("rest_other", "rest_tempo"), ("exercise_other", "exercise_tempo")):
        delta = participant_deltas(people[first], people[second])
        if len(delta):
            print(first, "to", second, "median F1 change (pp)", round(np.median(delta), 2),
                  "lower in", sum(delta < 0), "of", len(delta), "participants")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.results.open(encoding="utf8") as source:
        summarize(list(map(json.loads, source)), args.output)
