"""One-at-a-time sound detection sensitivity screen. Run from the repository root."""

import argparse
import csv
import json
import logging
import multiprocessing as mp
import random
from pathlib import Path

import numpy as np
from pcg.engine.config import DIAGNOSTIC_PARAMS, FALLBACK_PARAMS, METRIC_PARAMS
from .preliminary import cache, fp, uc, phase

OUT = Path("outputs/sensitivity")

# Input cropping changes the scoring interval. Garbage collection only affects memory.
SKIP = {"analysis_start_sec", "preprocess_force_gc"} | METRIC_PARAMS.keys() | DIAGNOSTIC_PARAMS.keys()
# Respect sample rate, quantile and timing constraints at the edges of the sweep.
SPECIAL = {
    "preprocess_target_sample_rate": (700, 800),
    "preprocess_bandpass_high_hz": (232, 295),
    "noise_segment_gate_quantile": (0.85, 0.95),
    "interval_v_long_ramp_end_fraction": (1.6, 2.4),
    "interval_v_long_reject_fraction": (2.1, 3),
    "peak_refine_super_gaussian_n": (4, 6),
    "pass3_state_edge_n_exp": (3, 5),
    "recovery_phase_stability_floor": (0.72, 1.0),
}
REPROCESS = {
    "min_peak_distance_sec",
    "trough_prominence_quantile",
    "noise_floor_quantile",
    "noise_window_sec",
    "trough_rejection_multiplier",
}


def variants(base):
    for key, v in base.items():
        if key in SKIP:
            continue
        if isinstance(v, bool):
            yield key, not v
            continue
        a, b = round(v * 0.8, 8), round(v * 1.2, 8)
        if isinstance(v, int):
            a, b = min(v - 1, round(a)), max(v + 1, round(b))
        for x in SPECIAL.get(key, (a, b)):
            yield key, x


# Test related controls jointly at the same two levels as their individual sweeps.
PAIRS = [
    ("envelope_smooth_window_ms", "min_peak_distance_sec"),
    ("pass1_pairing_confidence_threshold", "pairing_confidence_threshold"),
    ("s1_s2_expected_weissler_ref_et_ms", "s1_s2_expected_weissler_slope_ms_per_bpm"),
    ("noise_segment_merge_gap_ms", "noise_segment_expand_ms"),
]


def pair_cases(base):
    from itertools import product

    levels = {}
    for key, value in variants(base):
        levels.setdefault(key, []).append(value)
    for a, b in PAIRS:
        for values in product(levels[a], levels[b]):
            yield a + "+" + b, values


def sample():
    fitted = {p.stem for p in uc.manual_training()}
    pools = {k: [] for k in ("manual", "circor", "challenge", "pascal")}
    for g, w, ref in cache.recordings():
        if g == "fit" or (g == "manual" and w.name in fitted):
            continue
        path = cache.CACHE / g / (w.name + ".npz")
        if path.exists():
            k = g if g in pools else ("challenge" if g.startswith("training") else "pascal")
            pools[k].append((g, w, ref, path))
    rng = random.Random(20261216)
    for k, n in zip(pools, [16, 48, 36, 12]):
        yield from rng.sample(sorted(pools[k]), n)


def detect(hint, p, inputs):
    band, sr, floor, troughs, inverse, clean, audio = inputs
    env = clean if clean is not None else band
    noise = cache.run.compute_noise_event_segments(inverse, sr, p) if inverse is not None else []
    bpm, peak, recovery, _, curve, _, candidates = cache.run._run_pass1(env, sr, p, floor, troughs, hint)
    first, raw, data = cache.run.PeakClassifier(
        env, sr, p, bpm, floor, troughs, peak, recovery, curve, candidates
    ).classify_peaks()
    return dict(env=env, sr=sr, raw=raw, first=first, pairs=np.asarray(data.get("s1_s2_pairs", []))), noise


def heuristic(data, segments, p):
    info = dict(s1_s2_pairs=data["pairs"].tolist(), noise_event_segments=segments)
    sr = int(data["sr"])
    cache.run.run_pass3_correction(
        data["first"], data["raw"], info, data["env"], sr, dict(p, pass3_calculate_large_gaps=False)
    )
    if "pass3_state_boundaries" not in info:
        return np.array([]), np.array([])
    return uc.sounds(info, sr)


def study(job):
    """Reuse acoustic features only when the audio and sample rate are unchanged."""
    (g, w, ref, path), settings, base = job
    manual = g == "manual"
    hint = cache.manual._extract_start_bpm(w.name) if manual else None
    fallback = not base["enable_s1_classifier"]
    inputs = None if fallback else cache.run.preprocess_audio(str(w), base, None)
    with np.load(path) as z:
        d = dict(z)
    refs, windows = fp.references(ref) if manual else (d["labels"], d["windows"])
    second = np.asarray(cache.circor.s2_centers(cache.circor.load_tsv(ref))) if g == "circor" else None
    noise = [dict(start=a, end=b) for a, b in d["noise"]]
    original = heuristic(d, noise, base) if fallback else phase.production(d, noise, params=base)

    def score(pred):
        a, b = pred
        for tol in (0.06, 0.1):
            yield from fp.counts(refs, a, b, windows, manual, tol)[1:3]
            if second is not None:
                yield from fp.counts(second, b, a, windows, False, tol)[1:3]
            else:
                yield from (0, 0)

    rows = []
    for key, value in [("baseline", 0), *settings]:
        keys = key.split("+")
        values = value if isinstance(value, tuple) else (value,)
        p = base if key == "baseline" else {**base, **dict(zip(keys, values, strict=True))}
        dsp = any(
            k.startswith(("preprocess_", "hum_", "inverse_band_"))
            or k in ("enable_hum_removal", "envelope_smooth_window_ms")
            for k in keys
        )
        prep = cache.run.preprocess_audio(str(w), p, None) if dsp or REPROCESS.intersection(keys) else inputs
        data, segments = (d, noise) if fallback else detect(hint, p, prep)
        same = all(np.array_equal(data[k], d[k]) for k in ("first", "raw", "pairs"))
        if key == "baseline":
            assert same and np.array_equal(data["env"], d["env"]), w
        if not p["enable_s1_classifier"]:
            pred = heuristic(data, segments, p)
        else:
            probs, spec = cache.run.analyse_frames(prep[-1], prep[1]) if dsp else (d["probs"], d["spec"])
            pred = phase.production(dict(data, probs=probs, spec=spec), segments, params=p)
        changed = [int(not np.array_equal(a, b)) for a, b in zip(original, pred)]
        if key == "baseline":
            assert not any(changed), w
        rows.append((g, w.name, key, value, int(not same), *changed, *score(pred)))
    return rows


def summarize(rows, cases):
    """Pair each variation with its own recording's control, retaining cancellation across files."""
    ids = ["group", "record"]
    keys = ["key", "value"]
    control = rows[rows.key == "baseline"].drop_duplicates().set_index(ids, verify_integrity=True)
    data = rows[rows.key != "baseline"].copy()
    expected = {(key, str(v)) for key, v in cases}
    if set(data.groupby(keys).size().index) != expected or data.duplicated(ids + keys).any():
        raise ValueError("Unexpected or duplicate variations")
    if not data.groupby(keys).size().eq(len(control)).all():
        raise ValueError("Incomplete sensitivity screen")
    paired = control.loc[data.set_index(ids).index]
    cols = ["seed", "s1", "s2"]
    for tol in ("60", "100"):
        for label, mask, prefix in (
            ("local_s1", data.group == "manual", ""),
            ("public_s1", data.group != "manual", ""),
            ("circor_s2", data.group == "circor", "s2"),
        ):
            name = label + "_" + tol
            counts = [prefix + kind + tol for kind in ("fn", "fp")]
            changes = data[counts].to_numpy() - paired[counts].to_numpy()
            changes[~mask.to_numpy()] = 0
            data[name] = changes.sum(axis=1)
            data[name + "_abs"] = np.abs(changes).sum(axis=1)
            cols.extend([name, name + "_abs"])
    return data.groupby(keys)[cols].sum(), control


def raw_path(name):
    return OUT / (name.removeprefix("sensitivity-") + ".csv" if name != "sensitivity" else "raw.csv")


def report(cases, name):
    import pandas as pd

    rows = pd.read_csv(raw_path(name), dtype={"value": str})
    totals, control = summarize(rows, cases)
    if set(control.index) != {(g, w.name) for g, w, _, _ in sample()}:
        raise ValueError("Sample changed")
    print(control.groupby(level="group").sum(numeric_only=True))
    totals.to_csv(f"research/reports/{name}.csv")
    print(totals.groupby(level=0).max().sort_values("s1", ascending=False).head(20).to_string())


def run(base, cases, name):
    OUT.mkdir(exist_ok=True, parents=True)
    jobs = []
    for job in sample():
        step = 12 if job[0] == "manual" else len(cases)
        for i in range(0, len(cases), step):
            jobs.append((job, cases[i : i + step], base))
    random.Random(101).shuffle(jobs)
    print(len(cases), len(jobs), flush=True)
    with (
        raw_path(name).open("w", encoding="utf8", newline="") as f,
        mp.Pool(12, initializer=logging.disable, initargs=(logging.WARNING,)) as pool,
    ):
        writer = csv.writer(f)
        writer.writerow("group record key value seed s1 s2 fn60 fp60 s2fn60 s2fp60 fn100 fp100 s2fn100 s2fp100".split())
        for i, rows in enumerate(pool.imap_unordered(study, jobs), 1):
            writer.writerows(rows)
            f.flush()
            if i % 20 == 0:
                print(i, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("defaults", type=Path, help="JSON snapshot from ffaea96")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pairs", action="store_true", help="Test selected pairs of settings together")
    mode.add_argument(
        "--fallback", action="store_true", help="Exercise the phase settings with the learned classifier disabled"
    )
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    baseline = json.loads(args.defaults.read_text(encoding="utf-8-sig"))
    cases = list(variants(baseline))
    name = "sensitivity"
    if args.pairs:
        cases = list(pair_cases(baseline))
        name += "-pairs"
    if args.fallback:
        baseline["enable_s1_classifier"] = False
        cases = [case for case in cases if case[0] in FALLBACK_PARAMS]
        name += "-fallback"
    if not args.report_only:
        run(baseline, cases, name)
    report(cases, name)
