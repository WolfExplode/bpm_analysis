"""ECG reference beats and PCG window descriptors for heart-rate studies."""
import csv
import os
from typing import Dict, List, Tuple

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks, hilbert, resample_poly

WIN_SEC = 30.0
EDGE_SEC = 0.5          # ignore beats this close to a window edge
PCG_FS = 1000           # PCG analysed at this rate
ECG_FS = 500            # ECG R-peak detection rate


# ---------------------------------------------------------------------------
# WFDB (formats 16 and 32 only; enough for these two databases)
# ---------------------------------------------------------------------------

def read_header(hea_path: str) -> Dict:
    with open(hea_path, encoding="utf-8") as f:
        lines = [ln for ln in f if ln.strip() and not ln.startswith("#")]
    rec = lines[0].split()
    nsig, fs = int(rec[1]), float(rec[2])
    sigs = []
    for ln in lines[1:1 + nsig]:
        p = ln.split()
        sigs.append({"file": p[0], "fmt": int(p[1].split("x")[0].split(":")[0]),
                     "name": " ".join(p[8:]) if len(p) > 8 else str(len(sigs))})
    return {"nsig": nsig, "fs": fs, "sigs": sigs}


def memmap_signals(hea_path: str) -> Tuple[np.ndarray, Dict]:
    h = read_header(hea_path)
    fmt = h["sigs"][0]["fmt"]
    dtype = {16: "<i2", 32: "<i4"}[fmt]
    dat = os.path.join(os.path.dirname(hea_path), h["sigs"][0]["file"])
    mm = np.memmap(dat, dtype=dtype, mode="r")
    return mm.reshape(-1, h["nsig"]), h


# ---------------------------------------------------------------------------
# Windows
# ---------------------------------------------------------------------------

def _read_csv_rows(path: str, skip: int) -> List[List[str]]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    return rows[skip:]


def windows_senssmarttech(root: str) -> List[Dict]:
    meta = {}
    rows = _read_csv_rows(os.path.join(root, "Demographics.csv"), 1)
    for r in rows[1:]:
        if len(r) < 14 or not r[10]:
            continue
        meta[r[10].replace("_pcg", "")] = {"subject": r[1], "scenario": r[12]}
    out = []
    for base, m in sorted(meta.items()):
        pcg_hea = os.path.join(root, "WFDB", base + "_pcg.hea")
        ecg_hea = os.path.join(root, "WFDB", base + "_ecg.hea")
        if not (os.path.isfile(pcg_hea) and os.path.isfile(ecg_hea)):
            continue
        out.append({"dataset": "senssmarttech", "record": base, "start": 0.0,
                    "subject": m["subject"], "scenario": m["scenario"],
                    "pcg_hea": pcg_hea, "pcg_ch": 0, "ecg_hea": ecg_hea, "ecg_ch": 1})
    return out


def windows_ephnogram(root: str) -> List[Dict]:
    meta = {}
    for r in _read_csv_rows(os.path.join(root, "ECGPCGSpreadsheet.csv"), 1):
        if r and r[0]:
            meta[r[0]] = {"subject": r[1], "scenario": r[5]}
    out = []
    with open(os.path.join(root, "RECORDS"), encoding="utf-8") as f:
        recs = [ln.strip() for ln in f if ln.strip()]
    for rec in recs:
        name = os.path.basename(rec)
        hea = os.path.join(root, rec + ".hea")
        h = read_header(hea)
        names = [s["name"].upper() for s in h["sigs"]]
        if "ECG" not in names or "PCG" not in names:
            continue
        with open(hea, encoding="utf-8") as f:
            n = int(f.readline().split()[3])
        dur = n / h["fs"]
        m = meta.get(name, {"subject": "", "scenario": ""})
        for k in range(int(dur // WIN_SEC)):
            out.append({"dataset": "ephnogram", "record": name, "start": k * WIN_SEC,
                        "subject": m["subject"], "scenario": m["scenario"],
                        "pcg_hea": hea, "pcg_ch": names.index("PCG"),
                        "ecg_hea": hea, "ecg_ch": names.index("ECG")})
    return out


def load_window(w: Dict) -> Tuple[np.ndarray, np.ndarray]:
    """(pcg at PCG_FS, ecg at ECG_FS) for one window, float64."""
    def _seg(hea: str, ch: int, target: int) -> np.ndarray:
        mm, h = memmap_signals(hea)
        fs = int(h["fs"])
        a, b = int(w["start"] * fs), int((w["start"] + WIN_SEC) * fs)
        x = np.asarray(mm[a:b, ch], dtype=np.float64)
        x = x - np.mean(x)
        if fs != target:
            g = np.gcd(fs, target)
            x = resample_poly(x, target // g, fs // g)
        return x
    return _seg(w["pcg_hea"], w["pcg_ch"], PCG_FS), _seg(w["ecg_hea"], w["ecg_ch"], ECG_FS)


# ---------------------------------------------------------------------------
# ECG reference and segmenter-independent descriptors
# ---------------------------------------------------------------------------

def detect_r_peaks(ecg: np.ndarray, fs: int = ECG_FS) -> np.ndarray:
    """Pan-Tompkins-style R-peaks (seconds)."""
    b, a = butter(2, [5 / (fs / 2), 15 / (fs / 2)], "band")
    f = filtfilt(b, a, ecg)
    d = np.gradient(f) ** 2
    w = int(0.08 * fs)
    integ = np.convolve(d, np.ones(w) / w, "same")
    pk, _ = find_peaks(integ, height=0.3 * np.percentile(integ, 99), distance=int(0.27 * fs))
    b2, a2 = butter(2, [5 / (fs / 2), 40 / (fs / 2)], "band")
    g = filtfilt(b2, a2, ecg)
    sign = 1.0 if np.percentile(g, 99.5) >= -np.percentile(g, 0.5) else -1.0
    h = int(0.08 * fs)
    r = [lo + int(np.argmax(sign * g[lo:hi]))
         for p in pk for lo, hi in [(max(0, p - h), min(len(g), p + h))]]
    return np.unique(np.asarray(r)) / fs


def rr_quality(r: np.ndarray) -> Tuple[bool, float]:
    """Valid when >=10 beats and <=10% of RR deviate >25% from their local median."""
    if len(r) < 10:
        return False, 1.0
    rr = np.diff(r)
    local = np.array([np.median(rr[max(0, i - 2):i + 3]) for i in range(len(rr))])
    bad = float(np.mean(np.abs(rr / local - 1.0) > 0.25))
    return bad <= 0.10, bad


def envelope(pcg: np.ndarray, fs: int = PCG_FS) -> np.ndarray:
    b, a = butter(2, [25 / (fs / 2), 150 / (fs / 2)], "band")
    e = np.abs(hilbert(filtfilt(b, a, pcg)))
    w = int(0.02 * fs)
    return np.convolve(e, np.ones(w) / w, "same")


def template_lags(env: np.ndarray, r: np.ndarray, rr_med: float,
                  fs: int = PCG_FS) -> Dict[str, float]:
    """S1/S2 peak lags after R from the beat-normalised, R-aligned envelope mean."""
    n = int(rr_med * fs)
    beats = []
    for t in r:
        a = int(t * fs)
        if a + n <= len(env):
            seg = env[a:a + n]
            m = seg.max()
            if m > 0:
                beats.append(seg / m)
    if len(beats) < 5:
        return {"s1_lag": np.nan, "s2_lag": np.nan, "s2_s1_ratio": np.nan}
    tpl = np.mean(beats, axis=0)
    i1 = int(np.argmax(tpl[: int(0.15 * fs)]))
    lo, hi = i1 + int(0.10 * fs), int(0.65 * n)
    if hi <= lo + 2:
        return {"s1_lag": i1 / fs, "s2_lag": np.nan, "s2_s1_ratio": np.nan}
    i2 = lo + int(np.argmax(tpl[lo:hi]))
    return {"s1_lag": i1 / fs, "s2_lag": i2 / fs,
            "s2_s1_ratio": float(tpl[i2] / tpl[i1]) if tpl[i1] > 0 else np.nan}


def stage_a(w: Dict) -> Dict:
    """ECG reference + descriptors for one window (no segmenters)."""
    out = {k: w[k] for k in ("dataset", "record", "start", "subject", "scenario")}
    try:
        pcg, ecg = load_window(w)
    except Exception as exc:  # noqa: BLE001
        out.update(valid=False, reason=f"load: {exc}")
        return out
    r = detect_r_peaks(ecg)
    ok, bad = rr_quality(r)
    out.update(n_r=len(r), rr_bad_frac=bad, valid=ok, reason="" if ok else "ecg quality")
    if len(r) >= 2:
        hr = 60.0 / np.diff(r)
        out.update(hr_med=float(np.median(hr)),
                   hr_p5=float(np.percentile(hr, 5)), hr_p95=float(np.percentile(hr, 95)))
    if ok:
        out.update(template_lags(envelope(pcg), r, float(np.median(np.diff(r)))))
    out["r_peaks"] = r.tolist()
    return out
