"""ECG-referenced companion to pcg_library. Run with python -m benchmarking.adapters.vsmdb."""
import json
import logging
import multiprocessing
import tempfile
from pathlib import Path

from . import hr_band
from benchmarking.datasets import ROOT
from .pcg_library import score
import numpy as np
import soundfile as sf
from scipy.io import loadmat


def prepare(path):
    data = loadmat(path, simplify_cells=True, variable_names=["Fs", "pcg_audio"])
    fs, audio = data["Fs"], data["pcg_audio"]
    stamp = path.name[8:27]
    peaks = np.loadtxt(path.with_name(f"Peak_{stamp}.csv"), delimiter=";", skiprows=1, usecols=0)
    peaks = peaks[peaks > 0]
    if max(peaks) > len(audio):
        return None
    r = (peaks - 1) / fs
    lag = hr_band.template_lags(hr_band.envelope(audio, fs), r, np.median(np.diff(r)), fs)["s1_lag"]
    return path, r, lag, len(audio) / fs


def compare(task):
    path, r, lag, duration = task
    data = loadmat(path, simplify_cells=True, variable_names=["Fs", "pcg_audio"])
    audio = data["pcg_audio"]
    windows = [(hr_band.EDGE_SEC, duration - hr_band.EDGE_SEC)]
    labels = [float(t) for t in r + lag if windows[0][0] <= t <= windows[0][1]]
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / (path.stem + ".wav")
        sf.write(wav, audio / np.max(np.abs(audio)), data["Fs"], subtype="FLOAT")
        row = score((path.parents[1].name, wav, labels), windows)
        return dict(row, lag=lag, condition=path.parent.name)


if __name__ == "__main__":
    with multiprocessing.Pool(8, initializer=logging.disable, initargs=(logging.WARNING,)) as pool:
        files = sorted((ROOT / "vsmdb").rglob("*.mat"))
        valid = [item for item in pool.map(prepare, files) if item is not None]
        lag = float(np.nanmedian([item[2] for item in valid]))
        for row in pool.imap(compare, [(p, r, lag, d) for p, r, _, d in valid]):
            print(json.dumps(row), flush=True)
