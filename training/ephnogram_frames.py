"""ECG-labelled EPHNOGRAM windows for training the frame model.

EPHNOGRAM has no S1/S2 labels, but every recording carries a simultaneous ECG. Each
30 s window uses the same ECG reference as benchmarking/adapters/hr_band.py: R-peaks,
plus the window's S1 and S2 lags after R from its R-aligned PCG envelope template.
Frames are labelled from those times:

  S1      within S1_HALF of R + S1 lag
  S2      within S2_HALF of R + S2 lag
  other   the rest of a regular cardiac cycle
  ignored a margin around each sound (beat-to-beat timing varies), cycles whose RR
          differs from its neighbours by more than 25%, and time outside the R-peaks

Only windows that pass the ECG quality check, from recordings whose PCG the database
notes as "Good", and whose template timing is physiological (plausible_timing) are used.
Implausible timing means the R-peaks or the template picked the wrong event, and the
labels would then put S1 on S2. Inputs go through the engine's own preprocessing, as in the
benchmark, and are cached under outputs/frame_model/ephnogram/.
"""

import csv
import os
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from benchmarking.adapters import hr_band
from pcg.engine.audio_preprocessing import preprocess_audio
from pcg.engine.config import DEFAULT_PARAMS
from pcg.engine.frame_model import FRAME_RATE, frame_inputs

IGNORE = -1
S1_HALF, S1_MARGIN = 0.035, 0.07  # seconds: labelled half-width, ignored half-width
S2_HALF, S2_MARGIN = 0.03, 0.08
MIN_S1_LAG = 0.02
MAX_SYSTOLE_FRACTION = 0.5
CACHE = Path("outputs/frame_model/ephnogram")


def good_records(root):
    """Record names whose PCG the spreadsheet notes as Good."""
    with open(os.path.join(root, "ECGPCGSpreadsheet.csv"), encoding="utf-8", errors="replace") as f:
        rows = list(csv.reader(f))[1:]
    return {r[0] for r in rows if r and r[0] and r[8].strip().lower() == "good"}


def plausible_timing(ref):
    """S1 at least MIN_S1_LAG after R, and systole (S1 to S2) at most half the cycle."""
    s1, s2, hr = ref.get("s1_lag", np.nan), ref.get("s2_lag", np.nan), ref.get("hr_med", np.nan)
    if not (np.isfinite(s1) and np.isfinite(s2) and np.isfinite(hr) and hr > 0):
        return False
    return s1 >= MIN_S1_LAG and (s2 - s1) <= MAX_SYSTOLE_FRACTION * 60.0 / hr


def window_labels(r_peaks, s1_lag, s2_lag, n_frames):
    """Class per frame from R-peak times (s) and the window's S1/S2 lags after R."""
    y = np.full(n_frames, IGNORE, dtype=np.int64)
    r = np.asarray(r_peaks, dtype=float)
    if len(r) < 3:
        return y
    rr = np.diff(r)
    local = np.array([np.median(rr[max(0, i - 2):i + 3]) for i in range(len(rr))])
    regular = np.abs(rr / local - 1.0) <= 0.25
    t = np.arange(n_frames) / FRAME_RATE
    for start, end, ok in zip(r[:-1], r[1:], regular):
        if ok:
            y[(t >= start) & (t < end)] = 0
    for start, end, ok in zip(r[:-1], r[1:], regular):
        if not ok:
            continue
        for centre, half, margin, label in ((start + s1_lag, S1_HALF, S1_MARGIN, 1),
                                            (start + s2_lag, S2_HALF, S2_MARGIN, 2)):
            if centre >= end:
                continue
            d = np.abs(t - centre)
            y[(d <= margin) & (y != 1) & (y != 2)] = IGNORE
            y[d <= half] = label
    # The next cycle's S1 begins before its R-peak lag would place it in this cycle; the
    # loop above labels it from its own R-peak. Frames before the first R stay ignored.
    return y


def _window(task):
    w, a = task
    pcg, _ = hr_band.load_window(w)
    peak = np.max(np.abs(pcg)) or 1.0
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "w.wav")
        sf.write(path, (0.9 * pcg / peak).astype(np.float32), hr_band.PCG_FS, subtype="FLOAT")
        out = preprocess_audio(path, dict(DEFAULT_PARAMS))
    x = frame_inputs(out[6], out[1])
    y = window_labels(a["r_peaks"], a["s1_lag"], a["s2_lag"], len(x))
    return x, y


def load_windows(root, subjects=None, jobs=8):
    """Labelled windows [{"name", "subject", "x", "y"}] for the given subjects (all if None)."""
    from concurrent.futures import ProcessPoolExecutor

    good = good_records(root)
    wins = [w for w in hr_band.windows_ephnogram(root) if w["record"] in good
            and (subjects is None or w["subject"] in subjects)]
    CACHE.mkdir(parents=True, exist_ok=True)
    out, todo = [], []
    for w in wins:
        cached = CACHE / f"{w['record']}_{int(w['start'])}.npz"
        if cached.exists():
            with np.load(cached) as data:
                if data["y"].size:
                    out.append({"name": cached.stem, "subject": w["subject"], "x": data["x"], "y": data["y"]})
        else:
            todo.append((w, cached))
    if todo:
        with ProcessPoolExecutor(jobs) as ex:
            refs = list(ex.map(hr_band.stage_a, [w for w, _ in todo], chunksize=4))
            usable = [(w, a, c) for (w, c), a in zip(todo, refs)
                      if a.get("valid") and plausible_timing(a)]
            for (w, a, c), (x, y) in zip(usable, ex.map(_window, [(w, a) for w, a, _ in usable], chunksize=2)):
                np.savez_compressed(c, x=x, y=y)
                out.append({"name": c.stem, "subject": w["subject"], "x": x, "y": y})
        skipped = {c for (w, c) in todo} - {c for _, _, c in usable}
        for c in skipped:  # remember unusable windows so they are not re-measured
            np.savez_compressed(c, x=np.zeros((0, 1), np.float32), y=np.zeros(0, np.int64))
    return out
