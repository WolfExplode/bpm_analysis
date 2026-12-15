"""Screen a PCG-only motion proxy against the simultaneous Auricle accelerometer."""
import argparse
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

from benchmarking.datasets import ROOT
from benchmarking.adapters.auricle import channel_reader


def features(path):
    read, _, length = channel_reader(path)
    n = length // 1000
    axes = []
    for axis in "XYZ":
        data = read("Accelerometer_" + axis)[:n * 1000].reshape(-1, 20)
        axes.append(np.mean(data, axis=1))
    xyz = np.stack(axes)
    missing = ~np.isfinite(xyz).all(axis=0).reshape(n, 50).all(axis=1)
    for axis in xyz:
        good = np.flatnonzero(np.isfinite(axis))
        if len(good):
            axis[:] = np.interp(np.arange(len(axis)), good, axis[good])
    sos = butter(3, [0.5, 10], fs=50, btype="bandpass", output="sos")
    movement = sosfiltfilt(sos, xyz)
    power = (movement ** 2).sum(axis=0).reshape(n, 50).mean(axis=1)
    power[missing | (power <= 0)] = np.nan
    motion = 10 * np.log10(power / np.nanmedian(power))
    audio = read("Digital_Stethoscope")[:n * 1000].reshape(n, 1000)
    x = audio_features(audio)
    return np.column_stack([motion, x])


def audio_features(audio):
    """Use audio alone, including per-recording normalization."""
    audio = audio - audio.mean(axis=1, keepdims=True)
    spectrum = np.abs(np.fft.rfft(audio * np.hanning(1000))) ** 2
    bands = [(2, 25), (25, 60), (60, 120), (120, 200), (200, 300), (300, 500)]
    power = np.stack([spectrum[:, a:b].sum(axis=1) for a, b in bands], axis=1)
    db = 10 * np.log10(np.maximum(power, 1e-24))
    db[power.sum(axis=1) == 0] = np.nan
    relative = db - np.nanmedian(db, axis=0)
    shape = db - db.mean(axis=1, keepdims=True)
    return np.column_stack([relative, shape])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--root", type=Path, default=ROOT / "auricle-1.0.1")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for path in sorted(args.root.rglob("*.hea")):
        np.save(args.output / path.stem, features(path))


def participant_predictions(x, y, groups):
    """Estimate probabilities without fitting on any session of the evaluated participant."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import GroupKFold

    prob = np.empty(len(y))
    for a, b in GroupKFold(5).split(x, groups=groups):
        model = HistGradientBoostingClassifier(max_iter=80, max_leaf_nodes=15,
                                               early_stopping=False, random_state=0)
        model.fit(x[a], y[a])
        prob[b] = model.predict_proba(x[b])[:, 1]
    return prob


def crossfit(directory):
    """Estimate elevated motion from audio in non-flat seconds."""
    sessions = {p.stem: np.load(p) for p in sorted(directory.glob("*.npy"))}
    samples = np.vstack(list(sessions.values()))
    groups = np.repeat([name.rsplit("_", 1)[0] for name in sessions], [len(x) for x in sessions.values()])
    indices = np.flatnonzero(np.isfinite(samples).all(axis=1))
    y = samples[:, 0] >= 10
    prob = np.full(len(samples), np.nan)
    prob[indices] = participant_predictions(samples[indices, 1:], y[indices], groups[indices])
    offsets = np.cumsum([len(x) for x in sessions.values()])
    return dict(zip(sessions, np.split(prob, offsets[:-1]), strict=True))
