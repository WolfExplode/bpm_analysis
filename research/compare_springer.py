"""Compare native and Springer event centers on the CirCor subject split.

Run python -m research.compare_springer [model.npz ...] > scores.csv
Defaults to the original and PhysioNet 2016 Springer weights.
"""

import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from pathlib import Path

from benchmarking.adapters import circor as c
from references.springer2015 import compare_circor as ref


@lru_cache(None)
def load_model(path):
    return ref.load_springer_model(path)


def evaluate(pair, models):
    wav, tsv = pair
    gt = c.load_tsv(tsv)
    if not c.s1_centers(gt):
        return []
    windows = c.labeled_windows(gt)
    predictions = {"native": ref.yours_spans(wav, ref.DEFAULT_PARAMS)}
    for path in models:
        predictions[Path(path).stem] = ref.springer_spans(wav, load_model(path), ref.default_springer_hsmm_options())[0]
    rows = []
    for model, spans in predictions.items():
        for sound, centers in [("S1", c.s1_centers), ("S2", c.s2_centers)]:
            pred = c.filter_to_windows(centers(spans), windows)
            for tol, counts in c.score_file(centers(gt), pred, [], [0.06, 0.1]).items():
                rows.append(
                    [
                        Path(wav).stem,
                        model,
                        sound,
                        round(tol * 1000),
                        counts["tp"],
                        counts["fn"],
                        counts["fp"],
                        int(not spans),
                    ]
                )
    return rows


if __name__ == "__main__":
    models = sys.argv[1:] or [ref.MODEL_NPZ, ref.PN2016_NPZ]
    if len({"native", *(Path(p).stem for p in models)}) != len(models) + 1:
        raise SystemExit("Use distinct model names other than native.")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["record", "model", "sound", "ms", "tp", "fn", "fp", "empty"])
    with ProcessPoolExecutor(10) as pool:
        for results in pool.map(partial(evaluate, models=models), c.split_recordings(c.DEFAULT_ROOT)[1]):
            writer.writerows(results)
