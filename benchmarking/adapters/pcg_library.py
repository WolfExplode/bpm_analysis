"""Compare recording adaptation off/on using acoustic S1 labels in the PCG library.

python -m benchmarking.adapters.pcg_library [root] --workers 8 > outputs/library.jsonl
"""
import argparse
import csv
import json
import logging
import multiprocessing
import wave
from collections import defaultdict
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from unittest.mock import patch

from . import circor
from benchmarking.params import benchmark_params
from ..bench_scoring import filter_to_windows, s1_centers, score_file
from pcg.engine import correction, sound_classifier
from pcg.engine.config import param
from scipy.io import loadmat


ROOT = Path(__file__).resolve().parents[3] / "cardiology-research-library/Datasets/PCG"


def pascal(root):
    grouped = defaultdict(list)
    with (root / "set_a_timing.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            grouped[root / row["fname"]].append((row["sound"], int(row["location"])))
    with (root / "Btraining_normal_seg.csv").open(newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        for row in reader:
            path = root / "set_b" / ("normal__" + Path(row[0]).stem + ".wav")
            grouped[path] = [(state, int(x)) for state, x in zip(header[1:], row[1:]) if x]
    for path, events in grouped.items():
        with wave.open(str(path)) as wav:
            rate, length = wav.getframerate(), wav.getnframes()
        # Preserve published sample locations. Reject corrupt rows as a unit.
        valid = all(0 <= x < length and state in ("S1", "S2")
                    and (i == 0 or (events[i-1][1] < x and events[i-1][0] != state))
                    for i, (state, x) in enumerate(events))
        yield path.parent.name, path, [x / rate for s, x in events if s == "S1"] if valid else []


def challenge(root):
    for mat in sorted((root / "annotations/hand_corrected").glob("*/*.mat")):
        group = mat.parent.name.split("_")[0]
        yield group, root / group / (mat.name.split("_")[0] + ".wav"), mat


def challenge_spans(mat):
    rows = loadmat(mat, simplify_cells=True)["state_ans"].reshape(-1, 2)
    # One-based sample starts. Drop noise and incomplete sounds at boundaries.
    return [((int(a)-1)/2000, (int(b)-1)/2000, state)
            for (a, state), (b, following) in zip(rows, rows[1:])
            if state in ("S1", "S2", "systole", "diastole") and b > a
            and (state != "S1" or following == "systole")
            and (state != "S2" or following == "diastole")]


def score(task, windows=None, *, phase=False):
    group, wav, labels = task
    result = {"group": group, "file": wav.name}
    windows = windows or []
    if isinstance(labels, Path):
        spans = circor.load_tsv(labels) if group == "circor" else challenge_spans(labels)
        labels = s1_centers(spans)
        windows = circor.labeled_windows(spans)
    if not labels or not wav.exists():
        return dict(result, skip="empty or invalid labels" if not labels else "missing audio")
    result["beats"] = len(labels)
    params = benchmark_params()
    rate = int(param(params, "preprocess_target_sample_rate"))
    with ExitStack() as stack:
        if phase:
            stack.enter_context(patch.object(sound_classifier, "_combine_phase_scores",
                                             lambda t, f, p, scores: scores))
            stack.enter_context(patch.object(correction, "_frequent_s1_noise_overlap", return_value=False))
        else:
            stack.enter_context(patch.object(sound_classifier, "recording_evidence", return_value=0.0))
        base = circor.predict_centers(str(wav), params, rate)
    current = circor.predict_centers(str(wav), params, rate)
    for key, pred in (("off", base), ("on", current)):
        if pred is None:
            result.setdefault("no_output", []).append(key)
            pred = ([], [])
        result[key] = score_file(labels, *(filter_to_windows(p, windows) for p in pred))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, default=ROOT, nargs="?")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--phase", action="store_true",
                        help="Compare the phase model and repair guard against the previous detector. Include CirCor holdout.")
    args = parser.parse_args()
    tasks = [*pascal(args.root / "pascal-chs-2011"), *challenge(args.root / "physionet-challenge-2016")]
    if args.phase:
        _, held_out = circor.split_recordings(args.root / "circor-digiscope-1.0.3/training_data")
        tasks.extend(("circor", Path(wav), Path(tsv)) for wav, tsv in held_out)
    with multiprocessing.Pool(args.workers, initializer=logging.disable, initargs=(logging.WARNING,)) as pool:
        for row in pool.imap(partial(score, phase=args.phase), tasks, chunksize=4):
            print(json.dumps(row), flush=True)
