"""Standalone PPKE simulated fetal S1 stress test. Keep separate from human S1 scores."""
import argparse
import io
import json
import logging
import math
import multiprocessing
import tempfile
import wave
from pathlib import Path
from zipfile import ZipFile

from pcg.engine.config import param

from ..bench_scoring import score_file
from . import circor
from benchmarking.params import benchmark_params
from benchmarking.datasets import ROOT


def s1_labels(data, duration):
    header, *rows = data.decode("utf-8-sig").splitlines()
    if header != "Location;Value":
        raise ValueError(header)
    times = []
    for row in rows:
        location, state = row.split(";")
        t = float(location)
        if state not in ("S1", "S2") or not math.isfinite(t) or t < 0:
            raise ValueError(row)
        if state == "S1":
            if times and t <= times[-1]:
                raise ValueError(row)
            times.append(t)
    valid = [t for t in times if t < duration]
    if not valid:
        raise ValueError("No in-range S1 events")
    return valid, len(times) - len(valid)


def recordings(root):
    for group in ("normal", "noisy"):
        path = root / f"{group}_fpcg.zip"
        with ZipFile(path) as archive:
            names = archive.namelist()
            wavs = sorted(n for n in names if n.endswith(".wav"))
            if not wavs or [n[:-4] for n in wavs] != sorted(n[:-4] for n in names if n.endswith(".csv")):
                raise ValueError(f"Missing audio or labels in {path}")
            for name in wavs:
                yield group, path, name


def score(task):
    group, path, name = task
    with ZipFile(path) as archive:
        audio = archive.read(name)
        labels = archive.read(name[:-4] + ".csv")
    with wave.open(io.BytesIO(audio)) as wav:
        duration = wav.getnframes() / wav.getframerate()
    refs, dropped = s1_labels(labels, duration)
    params = benchmark_params()
    rate = int(param(params, "preprocess_target_sample_rate"))
    with tempfile.TemporaryDirectory() as folder:
        wav_path = Path(folder) / "input.wav"
        wav_path.write_bytes(audio)
        pred = circor.predict_centers(str(wav_path), params, rate)
    return dict(group=group, file=name, dropped=dropped, no_output=pred is None,
                scores=score_file(refs, *(pred or ([], []))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, default=ROOT / "ppke-simulated-fpcg-2026", nargs="?")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    with multiprocessing.Pool(args.workers, initializer=logging.disable, initargs=(logging.WARNING,)) as pool:
        for result in pool.imap(score, recordings(args.root)):
            print(json.dumps(result), flush=True)
