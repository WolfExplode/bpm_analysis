"""Paired benchmark: Huo et al. (2026) reference tracker vs Native engine (plus causal oracle bounds).

Evaluates all models on the exact same post-seed events (from event #3 onward) and labeled
windows so Huo 2026's 2-event ground-truth initialization is scored fairly against the
fully automatic native engine.

Usage:
    python -m references.huo2026.benchmark --groups physionet circor circor_other
    python -m references.huo2026.benchmark --inputs --models huo_faithful steelman_150ms oracle_35ms
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

for _v in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

from benchmarking.adapters.circor import labeled_windows  # noqa: E402
from benchmarking.bench_scoring import score_file  # noqa: E402

from .datasets import INPUTS_NATIVE, NATIVE, OUT, load_circor_murmurs, load_physionet_labels  # noqa: E402
from .huo_tracker import HuoConfig, preprocess_pcg, preset_configs, track_sound  # noqa: E402

PRESETS: Dict[str, HuoConfig] = preset_configs()
ORACLES: Dict[str, Tuple[float, str, bool]] = {
    # (half-width sec, period mode, clamp): coasting oracles hold their prediction on a miss;
    # clamping oracles land on the window edge nearest the true event.
    "oracle_35ms": (0.035, "med5", False),
    "oracle_35ms_fixed": (0.035, "fixed", False),
    "oracle_75ms": (0.075, "med5", False),
    "oracle_100ms": (0.100, "med5", False),
    "oracle_35ms_clamp": (0.035, "med5", True),
    "oracle_35ms_clamp_last": (0.035, "last", True),
    "oracle_35ms_clamp_fixed": (0.035, "fixed", True),
}
MIN_EVENT_SEC = 0.04
EDGE_SEC = 0.005
ALL_MODELS = [*PRESETS.keys(), *ORACLES.keys()]


def run_causal_oracle(
    labels: Sequence[Tuple[float, float]],
    half_width_sec: float,
    period_mode: str = "med5",
    clamp: bool = False,
) -> List[Tuple[float, float]]:
    """Perfect detector restricted to +/- half_width_sec around `t_cur + T`.

    If a ground-truth event center lies inside the window it locks onto it with zero error.
    Otherwise a coasting oracle (`clamp=False`) emits its prediction and continues from it,
    which is pessimistic; a clamping oracle (`clamp=True`) lands on the window edge nearest
    the true event. Neither is a strict upper bound (durations are carried from the last lock).
    """
    if len(labels) < 3:
        return []
    centers = np.array([(a + b) / 2.0 for a, b in labels], dtype=float)
    durs = np.array([b - a for a, b in labels], dtype=float)
    t0 = float(np.clip(centers[1] - centers[0], 0.25, 2.0))
    rr_hist = [t0]
    t_cur = float(centers[1])
    dur = float(durs[1])
    t_end = float(centers[-1]) + 0.15
    preds: List[Tuple[float, float]] = []
    while True:
        if period_mode == "fixed":
            step = t0
        elif period_mode == "last":
            step = rr_hist[-1]
        else:
            step = float(np.median(rr_hist[-5:]))
        pred = t_cur + step
        if pred > t_end:
            break
        dists = np.abs(centers - pred)
        idx = int(np.argmin(dists))
        if dists[idx] <= half_width_sec:
            det = float(centers[idx])
            dur = float(durs[idx])
            if det > t_cur + 0.15:
                rr_hist.append(float(np.clip(det - t_cur, 0.25, 2.0)))
            t_cur = det
        else:
            det = float(np.clip(centers[idx], pred - half_width_sec, pred + half_width_sec)) if clamp else pred
            if clamp and det > t_cur + 0.15:
                rr_hist.append(float(np.clip(det - t_cur, 0.25, 2.0)))
            t_cur = det
        preds.append((det - dur / 2.0, det + dur / 2.0))
    return preds


def clean_labels(labels: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """Drop leading events truncated at the recording start or shorter than MIN_EVENT_SEC.

    Such fragments (e.g. a 19 ms S2 at t = 0) are unusable as tracker seeds. Only the leading
    run is dropped, so later events and every model's scored region stay unchanged.
    """
    start = 0
    while start < len(labels) and (labels[start][0] <= EDGE_SEC or labels[start][1] - labels[start][0] < MIN_EVENT_SEC):
        start += 1
    return list(labels[start:])


def _in_scored_region(center: float, windows: Sequence[Tuple[float, float]], excluded: Sequence[Tuple[float, float]]) -> bool:
    if excluded and any(lo <= center <= hi for lo, hi in excluded):
        return False
    if windows and not any(lo <= center <= hi for lo, hi in windows):
        return False
    return True


def score_events(
    labels: Sequence[Tuple[float, float]],
    predictions: Sequence[Tuple[float, float]],
    windows: Sequence[Tuple[float, float]],
    excluded: Sequence[Tuple[float, float]] = (),
) -> List[Tuple[str, int, int, int, int]]:
    """Score onset, offset, and center at +/-60 ms and +/-100 ms from event #3 onward."""
    if len(labels) < 3:
        return []
    cutoff = (labels[1][1] + labels[2][0]) / 2.0
    # Filter ground truth events outside excluded spans (relevant for inputs/ noisy spans)
    gt_post = [
        (a, b) for a, b in labels[2:] if not (excluded and any(lo <= (a + b) / 2.0 <= hi for lo, hi in excluded))
    ]
    if not gt_post:
        return []
    valid_pred = [
        (a, b)
        for a, b in predictions
        if (a + b) / 2.0 >= cutoff and _in_scored_region((a + b) / 2.0, windows, excluded)
    ]
    rows: List[Tuple[str, int, int, int, int]] = []
    for kind, fn in (
        ("onset", lambda a, b: a),
        ("offset", lambda a, b: b),
        ("center", lambda a, b: (a + b) / 2.0),
    ):
        truth = [fn(a, b) for a, b in gt_post]
        detected = sorted(fn(a, b) for a, b in valid_pred)
        for tol, c in score_file(truth, detected, [], (0.06, 0.10)).items():
            rows.append((kind, round(tol * 1000), c["tp"], c["fn"], c["fp"]))
    return rows


def evaluate_record(row: Dict, models: Sequence[str], subgroup_map: Dict[str, str]) -> List[Tuple]:
    wav_path = Path(row["wav"])
    stem = wav_path.stem
    group = row["group"]
    subgroup = row.get("difficulty") or subgroup_map.get(stem) or subgroup_map.get(stem.split("_")[0], "unknown")

    # Only read audio if at least one non-oracle, non-native model is requested
    need_audio = any(m in PRESETS for m in models)
    sig = None
    if need_audio:
        audio, rate = sf.read(wav_path)
        sig = preprocess_pcg(audio, rate)

    excluded = row.get("excluded") or []
    windows = [] if group == "inputs" else labeled_windows(row["spans"])
    out_rows: List[Tuple] = []

    for sound in ("S1", "S2"):
        labels = clean_labels([(a, b) for a, b, k in row["spans"] if k == sound])
        if len(labels) < 3:
            continue
        native = [(a, b) for a, b, k in row["native"] if k == sound]
        for model in ("native", *models):
            n_events = 0
            n_ext = 0
            conf_sum = 0.0
            if model == "native":
                pred = native
                n_events = len(native)
            elif model in ORACLES:
                w_sec, pmode, clamp = ORACLES[model]
                pred = run_causal_oracle(labels, w_sec, pmode, clamp)
                n_events = len(pred)
            else:
                events = track_sound(sig, labels[:2], PRESETS[model])
                pred = [(e.onset_sec, e.offset_sec) for e in events]
                n_events = len(events)
                n_ext = sum(int(e.used_extended_search) for e in events)
                conf_sum = sum(e.confidence for e in events)
            for metric, ms, tp, fn, fp in score_events(labels, pred, windows, excluded):
                out_rows.append(
                    (group, subgroup, stem, sound, model, metric, ms, tp, fn, fp, n_events, n_ext, conf_sum)
                )
    return out_rows


def print_summary(csv_path: Path) -> None:
    agg: Dict[Tuple[str, str, str, int], List[int]] = defaultdict(lambda: [0, 0, 0])
    with csv_path.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key = (r["group"], r["model"], r["metric"], int(r["ms"]))
            agg[key][0] += int(r["tp"])
            agg[key][1] += int(r["fn"])
            agg[key][2] += int(r["fp"])

    groups = sorted({k[0] for k in agg})
    models = sorted({k[1] for k in agg})
    for group in groups:
        print(f"\n=== {group} (S1+S2 pooled) ===")
        print(f"  {'model':24s} | {'onset±100':>9s} {'offset±100':>10s} {'both_bnd±100':>12s} | {'center±60':>9s} {'center±100':>10s}")
        print("  " + "-" * 86)
        for model in models:
            def _f1(metric: str, ms: int) -> float:
                tp, fn, fp = agg[(group, model, metric, ms)]
                return 200.0 * tp / (2 * tp + fn + fp) if (2 * tp + fn + fp) else 0.0

            on_tp, on_fn, on_fp = agg[(group, model, "onset", 100)]
            off_tp, off_fn, off_fp = agg[(group, model, "offset", 100)]
            btp, bfn, bfp = on_tp + off_tp, on_fn + off_fn, on_fp + off_fp
            both_bnd = 200.0 * btp / (2 * btp + bfn + bfp) if (2 * btp + bfn + bfp) else 0.0
            print(
                f"  {model:24s} | {_f1('onset', 100):8.2f}% {_f1('offset', 100):9.2f}% {both_bnd:11.2f}% | "
                f"{_f1('center', 60):8.2f}% {_f1('center', 100):9.2f}%"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    parser.add_argument(
        "--models",
        nargs="+",
        choices=ALL_MODELS,
        default=["huo_faithful", "huo_literal", "steelman_150ms", "oracle_35ms"],
    )
    parser.add_argument("--groups", nargs="+", default=["physionet", "circor", "circor_other"])
    parser.add_argument("--inputs", action="store_true", help="Score consumer inputs/ cache instead of public cache")
    parser.add_argument("--limit", type=int, help="Optional per-group file cap for quick checks")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    cache_path = INPUTS_NATIVE if args.inputs else NATIVE
    out_path = args.output or (OUT / ("inputs_scores.csv" if args.inputs else "scores_full.csv"))
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with cache_path.open(encoding="utf-8") as src:
        records = [r for r in map(json.loads, src) if not r.get("skip")]

    if args.inputs:
        jobs = records[: args.limit] if args.limit else records
        subgroup_map: Dict[str, str] = {}
    else:
        jobs = []
        for g in args.groups:
            subset = [r for r in records if r["group"] == g]
            jobs.extend(subset[: args.limit] if args.limit else subset)
        subgroup_map = {**load_physionet_labels(), **load_circor_murmurs()}

    if not jobs:
        parser.error("No matching recordings in cache")

    worker = partial(evaluate_record, models=args.models, subgroup_map=subgroup_map)
    header = "group subgroup file sound model metric ms tp fn fp events extended confidence_sum".split()
    with out_path.open("w", newline="", encoding="utf-8") as f, ProcessPoolExecutor(args.workers) as pool:
        writer = csv.writer(f)
        writer.writerow(header)
        for i, rows in enumerate(pool.map(worker, jobs, chunksize=4), 1):
            writer.writerows(rows)
            if i % 250 == 0 or i == len(jobs):
                f.flush()
                print(f"[{i}/{len(jobs)}]", flush=True)

    print_summary(out_path)


if __name__ == "__main__":
    main()
