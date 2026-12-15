"""Replay production and short_margin on Auricle and retain candidate evidence."""
import argparse
import json
import logging
import multiprocessing as mp
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from pcg.engine import run, sound_classifier as sc
from pcg.engine.config import DEFAULT_PARAMS
from benchmarking.datasets import ROOT
from benchmarking.adapters.auricle import signals
from .short_cycles import detect


def compare(path):
    pcg, _, _ = signals(path)
    pcg = np.nan_to_num(pcg - np.nanmedian(pcg))
    inputs = {}
    traces = {}
    decode = sc._decode_cycles

    def capture(raw, env, sr, initial, data, **kwargs):
        inputs.update(raw=raw, env=env, sr=sr, probs=kwargs["frame_probs"], spec=kwargs["frame_spectra"])
        return sc.apply_s1_classifier(raw, env, sr, initial, data, **kwargs)

    def trace(times, scores, **kwargs):
        mask = decode(times, scores, **kwargs)
        name = "simplified" if kwargs.get("interval_cost") else "production"
        traces[name] = (times, scores, mask)
        return mask

    with tempfile.TemporaryDirectory() as folder, patch.object(run, "apply_s1_classifier", capture), \
            patch.object(sc, "_decode_cycles", trace):
        wav = Path(folder) / "pcg.wav"
        sf.write(wav, pcg * (0.9 / (np.max(np.abs(pcg)) or 1)), 1000, subtype="FLOAT")
        result = run.run_analysis(str(wav), dict(DEFAULT_PARAMS), None)
        if not result.ok:
            raise RuntimeError(path)
        _, first, pairs = next(detect(**inputs, variants=["short_margin"]))
    sr = inputs["sr"]
    noise = result.analysis_data.get("noise_event_segments", [])
    simplified = dict(s1_s2_pairs=pairs, noise_event_segments=noise, s1_classifier_applied=True)
    run.run_pass3_correction(first, inputs["raw"], simplified, inputs["env"], sr,
                             dict(DEFAULT_PARAMS, pass3_calculate_large_gaps=False))

    def predictions(data):
        return [[(a + b) / 2 / sr for a, b, k, _ in data["pass3_state_boundaries"] if k == kind]
                for kind in ("S1", "S2")]

    times = traces["production"][0]
    np.testing.assert_array_equal(times, traces["simplified"][0])
    row = dict(record=path.stem, production=predictions(result.analysis_data),
               simplified=predictions(simplified), times=times.tolist(),
               noise=[[float(n["start"]), float(n["end"])] for n in noise],
               raw=(inputs["raw"] / sr).tolist(), centered=(first / sr).tolist(),
               frame=np.rint(inputs["probs"][:, 1] * 100).astype(int).tolist())
    for name, (_, scores, mask) in traces.items():
        row[name + "_scores"] = scores.round(5).tolist()
        row[name + "_anchors"] = times[mask].tolist()
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--root", type=Path, default=ROOT / "auricle-1.0.1")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    paths = sorted(args.root.rglob("*.hea"))
    if not paths:
        parser.error("No recordings found")
    with mp.Pool(args.workers, initializer=logging.disable, initargs=(logging.WARNING,)) as pool:
        with args.output.open("w", encoding="utf8") as stream:
            for row in pool.imap_unordered(compare, paths):
                print(json.dumps(row, allow_nan=False), file=stream, flush=True)
