"""Before/after benchmark for the recording-specific S2 template (s2_template_refine).

Runs the native engine per recording with each arm's parameter overrides and scores
S1 and S2 centers at +/-60 and +/-100 ms inside labeled windows. CirCor uses the
subject-held-out split; PhysioNet 2016 uses every hand-corrected recording.

    python -m research.s2_template [--limit N] [--workers N]
"""

import argparse
import csv
import json
import logging
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

from benchmarking.adapters import circor, pcg_library  # noqa: E402
from benchmarking.bench_scoring import filter_to_windows, s1_centers, s2_centers, score_file  # noqa: E402
from benchmarking.datasets import CIRCOR_TRAINING, PHYSIONET_2016  # noqa: E402
from pcg.engine import run_analysis  # noqa: E402
from pcg.engine.config import DEFAULT_PARAMS  # noqa: E402

OUT = Path("outputs/s2_template")
ARMS = {
    "baseline": {},
    "template": {"s2_template_refine": True},
    "template_fill": {"s2_template_refine": True, "s2_template_fill": True},
}
TOLS = (0.06, 0.10)


def recordings():
    for wav, tsv in circor.split_recordings(CIRCOR_TRAINING)[1]:
        yield "circor", str(wav), str(tsv)
    for _, wav, mat in pcg_library.challenge(PHYSIONET_2016):
        yield "physionet", str(wav), str(mat)


def evaluate(task):
    logging.disable(logging.WARNING)
    group, wav, labels = task
    spans = circor.load_tsv(labels) if group == "circor" else pcg_library.challenge_spans(labels)
    if not s1_centers(spans):
        return []
    windows = circor.labeled_windows(spans)
    rows = []
    sr = DEFAULT_PARAMS["preprocess_target_sample_rate"]
    for arm, overrides in ARMS.items():
        result = run_analysis(wav, {**DEFAULT_PARAMS, **overrides}, None)
        pred = [(a / sr, b / sr, k) for a, b, k, _ in result.analysis_data["pass3_state_boundaries"]] if result.ok else []
        p1 = filter_to_windows(s1_centers(pred), windows)
        p2 = filter_to_windows(s2_centers(pred), windows)
        for sound, truth, mine, other in (("S1", s1_centers(spans), p1, p2), ("S2", s2_centers(spans), p2, p1)):
            for tol, c in score_file(truth, mine, other, TOLS).items():
                rows.append((group, Path(wav).stem, arm, sound, round(tol * 1000), c["tp"], c["fn"], c["fp"], c["flip"]))
    return rows


def summarize(path):
    agg = defaultdict(lambda: np.zeros(4, dtype=int))
    per_file = defaultdict(lambda: defaultdict(int))
    with path.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            counts = np.array([int(r[k]) for k in ("tp", "fn", "fp", "flip")])
            agg[(r["group"], r["arm"], r["sound"], r["ms"])] += counts
            per_file[(r["group"], r["file"], r["sound"], r["ms"])][r["arm"]] += int(r["fn"]) + int(r["fp"])
    lines = []
    for group in sorted({k[0] for k in agg}):
        lines.append(f"\n{group}: errors (misses + extras) and F1, +/-60 ms | +/-100 ms")
        for sound in ("S1", "S2"):
            for arm in ARMS:
                cells = []
                for ms in ("60", "100"):
                    tp, fn, fp, flip = agg[(group, arm, sound, ms)]
                    f1 = 200 * tp / max(1, 2 * tp + fn + fp)
                    cells.append(f"{fn + fp:6d} err {f1:6.2f}% flip {flip:5d}")
                lines.append(f"  {sound} {arm:14s} " + " | ".join(cells))
            for arm in list(ARMS)[1:]:
                for ms in ("60", "100"):
                    d = [v[arm] - v["baseline"] for (g, _, s, m), v in per_file.items()
                         if g == group and s == sound and m == ms]
                    lines.append(f"    {sound} {arm} vs baseline @{ms}ms: improved {sum(x < 0 for x in d)}, "
                                 f"worsened {sum(x > 0 for x in d)}, net {sum(d):+d}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, help="Use every Nth recording per group for a quick check")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = list(recordings())
    if args.limit:
        tasks = [t for g in ("circor", "physionet") for t in [x for x in tasks if x[0] == g][::args.limit]]
    path = OUT / ("scores_subset.csv" if args.limit else "scores.csv")
    with path.open("w", newline="", encoding="utf-8") as f, ProcessPoolExecutor(args.workers) as pool:
        writer = csv.writer(f)
        writer.writerow(["group", "file", "arm", "sound", "ms", "tp", "fn", "fp", "flip"])
        for i, rows in enumerate(pool.map(evaluate, tasks, chunksize=4), 1):
            writer.writerows(rows)
            if i % 500 == 0:
                print(f"[{i}/{len(tasks)}]", flush=True)
    text = summarize(path)
    print(text)
    (OUT / (path.stem + ".txt")).write_text(text + "\n" + json.dumps(ARMS) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
