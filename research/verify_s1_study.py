"""Check study counts against the end-to-end native pipeline on every evaluation file."""

import json
import logging
import multiprocessing as mp
from .ablate_s1 import counts
import numpy as np
from .cache_s1_study import CACHE, DEFAULT_PARAMS, manual, recordings, run


def verify(task):
    group, wav, _ = task
    hint = manual._extract_start_bpm(wav.name) if group == "manual" else None
    result = run.run_analysis(str(wav), DEFAULT_PARAMS.copy(), hint)
    sr = result.sample_rate
    states = result.analysis_data.get("pass3_state_boundaries", [])
    first, second = [
        np.array(sorted((a / sr + b / sr) / 2 for a, b, s, _ in states if s == kind)) for kind in ("S1", "S2")
    ]
    with np.load(CACHE / group / (wav.name + ".npz")) as d:
        assert np.array_equal(result.all_raw_peaks, d["raw"]), wav
        values = [
            counts(d["labels"], first, second, d["windows"], group == "manual", tol) for tol in (0.1, 0.06)
        ]
    return [group, wav.name, values]


if __name__ == "__main__":
    jobs = [t for t in recordings() if t[0] != "fit" and (CACHE / t[0] / (t[1].name + ".npz")).exists()]
    with mp.Pool(12, initializer=logging.disable, initargs=(logging.WARNING,)) as pool:
        for row in pool.imap_unordered(verify, jobs):
            print(json.dumps(row), flush=True)
