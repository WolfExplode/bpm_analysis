"""Compare candidate decisions with a saved copy of sound_classifier.py."""

from importlib.util import module_from_spec, spec_from_file_location
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import numpy as np

from pcg.engine import sound_classifier as sc
from . import bench_states, unified_check as uc, unified_phase as phase, unified_s2 as s2

OUT = Path("outputs/decoder_check")


@lru_cache(maxsize=1)
def previous_classifier():
    spec = spec_from_file_location("pcg.engine.before", OUT / "before.py")
    before = module_from_spec(spec)
    spec.loader.exec_module(before)
    before._model = sc._model
    return before


def compare(d):
    noise = [dict(start=a, end=b) for a, b in d["noise"]]
    results = []
    for module in (previous_classifier(), sc):
        with patch.object(phase.fp, "sc", module):
            result = phase.production(d, noise)
        results.append(result)
    for old, new in zip(*results):
        np.testing.assert_array_equal(old, new)
    return results[1]


def manual(job):
    wav, ref, fitted = job
    with np.load(Path("outputs/s1_study/manual") / (wav.name + ".npz")) as z:
        pred = compare(dict(z))
    return uc.manual_counts(job, {"baseline": pred}, s1_only=True)


def cached(path, predictor, full=False):
    with np.load(path) as z:
        d = dict(z)
    pred = compare(d)
    return d, {"baseline": pred}


def public(path):
    with patch.object(bench_states, "cached", cached):
        return bench_states.public(path)


def circor(job):
    with patch.object(bench_states, "cached", cached):
        return bench_states.circor(job)


def report():
    import pandas as pd

    parts = []
    for stage in ("manual", "circor", "public"):
        old = pd.read_csv(Path("outputs/simple_scores_verified") / f"{stage}.csv")
        new = pd.read_csv(OUT / f"{stage}.csv")
        keys = ["group", "record", "tolerance"]
        expected = old[old.model == "baseline"].set_index(keys, verify_integrity=True).sort_index()
        pd.testing.assert_frame_equal(new.set_index(keys, verify_integrity=True).sort_index(), expected)
        if stage == "public":
            new = new[new.group != "circor"]
        parts.append(new)
    data = pd.concat(parts)
    data["errors"] = data.fn + data.fp
    totals = data.groupby(["group", "tolerance"])[["tp", "fn", "fp", "flip", "errors"]].sum()
    print(totals)
    totals.to_csv("research/reports/decoder-check.csv")


if __name__ == "__main__":
    uc.evaluate("manual", 9, output=OUT, worker=manual)
    s2.evaluate_circor(9, OUT, circor)
    uc.evaluate("public", 9, output=OUT, worker=public)
    report()
