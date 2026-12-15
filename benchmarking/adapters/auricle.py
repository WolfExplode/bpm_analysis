"""ECG-referenced Auricle benchmark. Run extract once, then summarize the JSONL."""
import argparse
import json
import logging
import multiprocessing
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, find_peaks, resample_poly, sosfiltfilt

from pcg.engine.config import DEFAULT_PARAMS, param

from . import circor, hr_band as hr
from benchmarking.datasets import ROOT


def channel_reader(path):
    mm, header = hr.memmap_signals(path)
    if header["fs"] != 1000 or any(s["fmt"] != 32 for s in header["sigs"]):
        raise ValueError(path)
    lines = path.read_text().splitlines()
    names = [s["name"] for s in header["sigs"]]

    def read(name):
        i = names.index(name)
        gain, baseline = lines[i + 1].split()[2].split("/")[0].rstrip(")").split("(")
        data = mm[:, i].astype(float)
        data[data == -2147483648] = np.nan
        return (data - float(baseline)) / float(gain)

    return read, names, len(mm)


def signals(path):
    read, names, length = channel_reader(path)
    activity = read("Activity_Annotations") if "Activity_Annotations" in names else np.full(length, 9)
    return read("Digital_Stethoscope"), read("ECG"), np.rint(np.nan_to_num(activity, nan=9)).astype(int)


def reference_windows(pcg, ecg):
    for start in range(0, len(ecg), 30000):
        end = min(start + 30000, len(ecg))
        left = max(0, start - 1000)
        x = ecg[left:end + 1000]
        row = dict(start=start, end=end, valid=False)
        if end - start >= 10000 and np.isfinite(x).all():
            r = hr.detect_r_peaks(resample_poly(x - x.mean(), 1, 2)) + left / 1000
            r = r[(r >= start / 1000) & (r < end / 1000)]
            ok, bad = hr.rr_quality(r)
            row.update(r=r.tolist(), bad=bad)
            if ok and r[0] - start / 1000 < 2 and end / 1000 - r[-1] < 2:
                lag = hr.template_lags(hr.envelope(pcg[start:end]), r - start / 1000,
                                       float(np.median(np.diff(r))))["s1_lag"]
                row.update(valid=True, lag=lag if np.isfinite(lag) else None)
        yield row


def quality_checks(pcg, ecg):
    """Find constant full seconds and an independent amplitude-based QRS estimate."""
    n = len(pcg) // 1000
    flat = np.flatnonzero(np.ptp(pcg[:n * 1000].reshape(n, -1), axis=1) == 0)
    sos = butter(3, [8, 30], fs=1000, btype="bandpass", output="sos")
    y = np.abs(sosfiltfilt(sos, np.nan_to_num(ecg)))
    beats = []
    for start in range(0, len(y), 30000):
        x = y[start:start + 30000]
        peaks = find_peaks(x, height=0.45 * np.percentile(x, 99.5), distance=270)[0]
        beats.append(((peaks + start) / 1000).tolist())
    return flat.tolist(), beats


def extract(path):
    pcg, ecg, activity = signals(path)
    flat, check = quality_checks(pcg, ecg)
    changes = np.r_[0, np.flatnonzero(np.diff(activity)) + 1]
    missing = int(np.isnan(pcg).sum())
    pcg = np.nan_to_num(pcg - np.nanmedian(pcg))
    windows = list(reference_windows(pcg, ecg))
    with tempfile.TemporaryDirectory() as folder:
        wav = Path(folder) / "pcg.wav"
        sf.write(wav, pcg * (0.9 / (np.max(np.abs(pcg)) or 1)), 1000, subtype="FLOAT")
        params = dict(DEFAULT_PARAMS)
        pred = circor.predict_centers(str(wav), params, int(param(params, "preprocess_target_sample_rate")))
    return dict(record=path.stem, length=len(pcg), missing=missing, windows=windows,
                flat=flat, check=check,
                activity=np.column_stack((changes, activity[changes])).tolist(),
                no_output=pred is None, pred=pred or ([], []))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--root", type=Path, default=ROOT / "auricle-1.0.1")
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    paths = sorted(args.root.rglob("*.hea"))
    if not paths:
        parser.error("No Auricle headers found")
    with multiprocessing.Pool(args.workers, initializer=logging.disable, initargs=(logging.WARNING,)) as pool:
        with args.output.open("w", encoding="utf8") as out:
            for row in pool.imap_unordered(extract, paths):
                print(json.dumps(row, allow_nan=False), file=out, flush=True)


if __name__ == "__main__":
    main()
