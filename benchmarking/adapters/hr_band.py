#!/usr/bin/env python3
"""ECG-referenced S1 detection by heart-rate band (EPHNOGRAM, SensSmartTech).

Neither database labels S1/S2 (see docs/adr/0003). Reference beats come from
ECG R-peaks found here; the reference S1 time is R + one per-dataset lag
measured from the R-aligned PCG envelope, so the reference does not depend on
any segmenter. Recordings are cut into 30 s windows; each window is binned by
its ECG median heart rate and scored with bench_scoring at 60/100 ms.

Segmenters:
  springer        Springer LR-HSMM port, original weights, one autocorrelation
                  heart rate (and systolic interval) per window
  springer_ecghr  same, but the ECG heart-rate curve drives the diastole
                  duration prior (the systolic interval stays autocorrelation)
  springer_oracle ECG heart-rate curve plus the window's template S1-to-S2
                  interval as the systolic prior (an upper bound, not a method)
  native         pcg.engine.run_analysis with DEFAULT_PARAMS

Per-window descriptors (segmenter independent), from the R-aligned envelope
template: S1 lag after R, S2 lag after R, S2/S1 template peak ratio.

Usage:
  python benchmarking/adapters/hr_band.py --dataset senssmarttech --root DIR
      [--out results.csv] [-j N] [--max-per-band 40] [--seed 0]
"""

import argparse
import csv
import json
import os
import random
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional, Tuple

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_BENCH_DIR = os.path.dirname(_THIS_DIR)
_ROOT = os.path.dirname(_BENCH_DIR)
_SPRINGER_DIR = os.path.join(_ROOT, "springer2015")
for _p in (_BENCH_DIR, _ROOT, _SPRINGER_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf-8-sig"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]

import logging  # noqa: E402

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from scipy.signal import butter, filtfilt, find_peaks, hilbert, resample_poly  # noqa: E402

from bench_scoring import derive_metrics, filter_to_windows, score_file  # noqa: E402

WIN_SEC = 30.0
EDGE_SEC = 0.5          # ignore beats this close to a window edge
PCG_FS = 1000           # PCG analysed at this rate
ECG_FS = 500            # ECG R-peak detection rate
TOLERANCES = (0.06, 0.10)
SEGMENTERS = ("springer", "springer_ecghr", "springer_oracle", "native")
SPRINGER_MODEL = os.path.join(_SPRINGER_DIR, "springer_original.npz")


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


# ---------------------------------------------------------------------------
# Segmenters
# ---------------------------------------------------------------------------

_MODEL: Optional[Dict] = None
_OPTIONS: Optional[Dict] = None
_PARAMS: Optional[Dict] = None
_TMP: Optional[str] = None


def _init_worker() -> None:
    global _MODEL, _OPTIONS, _PARAMS, _TMP
    logging.disable(logging.WARNING)
    from springer_hsmm.model_io import load_springer_model
    from springer_hsmm.options import default_springer_hsmm_options
    from pcg.engine.config import DEFAULT_PARAMS
    _MODEL = load_springer_model(SPRINGER_MODEL)
    _OPTIONS = default_springer_hsmm_options()
    _PARAMS = dict(DEFAULT_PARAMS)
    _TMP = tempfile.mkdtemp(prefix="hr_band_")


def _runs(states: np.ndarray, value: int, fs: float) -> List[float]:
    m = np.concatenate(([0], (states == value).astype(np.int8), [0]))
    d = np.diff(m)
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return [((s + e - 1) / 2.0) / fs for s, e in zip(starts, ends)]


def run_springer(pcg: np.ndarray, hr_curve=None, systole: Optional[float] = None,
                 info: Optional[Dict] = None) -> Tuple[List[float], List[float]]:
    from springer_hsmm.run import run_springer_segmentation_algorithm
    assert _MODEL is not None
    states, _, dbg = run_springer_segmentation_algorithm(
        pcg, PCG_FS, _MODEL["B_matrix"], _MODEL["pi_vector"],
        _MODEL["total_obs_distribution"], _OPTIONS, heart_rate_curve=hr_curve,
        systolic_time_override=systole, return_debug=True)
    if info is not None:
        info["schmidt_hr"] = float(dbg["schmidt_heart_rate"])
        info["schmidt_systole"] = float(dbg["schmidt_systolic_time_interval"])
    states = np.asarray(states)
    return _runs(states, 1, PCG_FS), _runs(states, 3, PCG_FS)


def run_native(pcg: np.ndarray, tag: str) -> Optional[Tuple[List[float], List[float]]]:
    from pcg.engine import run_analysis
    assert _TMP is not None and _PARAMS is not None
    path = os.path.join(_TMP, f"{tag}.wav")
    peak = np.max(np.abs(pcg)) or 1.0
    sf.write(path, (0.9 * pcg / peak).astype(np.float32), PCG_FS, subtype="FLOAT")
    try:
        res = run_analysis(path, _PARAMS, None)
    finally:
        os.remove(path)
    if not res.ok:
        return None
    sr = float(res.sample_rate)
    b = res.analysis_data.get("pass3_state_boundaries") or []
    s1 = [(x[0] + x[1]) / 2.0 / sr for x in b if str(x[2]).upper() == "S1"]
    s2 = [(x[0] + x[1]) / 2.0 / sr for x in b if str(x[2]).upper() == "S2"]
    return s1, s2


def pred_systole(s1: List[float], s2: List[float]) -> float:
    """Median predicted S1-centre to following S2-centre interval within a cycle."""
    s1, s2 = sorted(s1), np.asarray(sorted(s2))
    iv = []
    for i, t in enumerate(s1):
        nxt = s1[i + 1] if i + 1 < len(s1) else np.inf
        c = s2[(s2 > t) & (s2 < nxt)]
        if len(c):
            iv.append(c[0] - t)
    return float(np.median(iv)) if iv else np.nan


def stage_b(task: Tuple[Dict, Dict, float]) -> List[Dict]:
    w, a, lag = task
    pcg, _ = load_window(w)
    r = np.asarray(a["r_peaks"])
    ref = [t + lag for t in r if EDGE_SEC <= t + lag <= WIN_SEC - EDGE_SEC]
    win = [(EDGE_SEC, WIN_SEC - EDGE_SEC)]
    rr = np.diff(r)
    curve = ((r[:-1] + r[1:]) / 2.0, 60.0 / rr)
    rows = []
    for seg in SEGMENTERS:
        row = {k: a.get(k) for k in ("dataset", "record", "start", "subject", "scenario",
                                     "hr_med", "hr_p5", "hr_p95", "s1_lag", "s2_lag",
                                     "s2_s1_ratio")}
        row.update(segmenter=seg, n_ref=len(ref))
        try:
            if seg == "springer":
                pred = run_springer(pcg, info=row)
            elif seg == "springer_ecghr":
                pred = run_springer(pcg, curve)
            elif seg == "springer_oracle":
                sys_t = a.get("s2_lag", np.nan) - a.get("s1_lag", np.nan)
                if not np.isfinite(sys_t):
                    raise ValueError("no template systole")
                pred = run_springer(pcg, curve, systole=float(sys_t))
            else:
                pred = run_native(pcg, f"{w['record']}_{int(w['start'])}")
        except Exception as exc:  # noqa: BLE001
            pred = None
            row["error"] = str(exc)[:200]
        if pred is None:
            row["failed"] = True
            for tol in TOLERANCES:
                row.update({f"tp{tol}": 0, f"fn{tol}": len(ref), f"fp{tol}": 0, f"flip{tol}": 0})
            rows.append(row)
            continue
        s1 = filter_to_windows(pred[0], win)
        s2 = filter_to_windows(pred[1], win)
        counts = score_file(ref, s1, s2, TOLERANCES)
        for tol, c in counts.items():
            row.update({f"{k}{tol}": v for k, v in c.items()})
        row.update(failed=False, n_pred_s1=len(s1), pred_systole=pred_systole(pred[0], pred[1]))
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def band_of(hr: float, width: int = 10) -> int:
    return int(hr // width) * width


def select(valid: List[Dict], max_per_band: int, seed: int) -> List[Dict]:
    rng = random.Random(seed)
    by: Dict[int, List[Dict]] = {}
    for a in valid:
        by.setdefault(band_of(a["hr_med"]), []).append(a)
    out = []
    for b in sorted(by):
        items = by[b]
        rng.shuffle(items)
        out.extend(items[:max_per_band] if max_per_band > 0 else items)
    return out


def summarise(rows: List[Dict]) -> List[Dict]:
    out = []
    keys = sorted({(r["segmenter"], band_of(r["hr_med"])) for r in rows})
    for seg, b in keys:
        rs = [r for r in rows if r["segmenter"] == seg and band_of(r["hr_med"]) == b]
        s = {"segmenter": seg, "band": b, "windows": len(rs),
             "subjects": len({r["subject"] for r in rs}),
             "failed": sum(1 for r in rs if r.get("failed")),
             "ref_beats": sum(r["n_ref"] for r in rs)}
        for tol in TOLERANCES:
            c = {k: sum(r[f"{k}{tol}"] for r in rs) for k in ("tp", "fn", "fp", "flip")}
            m = derive_metrics(c)
            s.update({f"se{tol}": m["se"], f"ppv{tol}": m["ppv"], f"f1{tol}": m["f1"],
                      f"flip_frac{tol}": c["flip"] / max(1, c["tp"] + c["fn"])})
        for k in ("pred_systole", "s1_lag", "s2_lag", "s2_s1_ratio", "schmidt_hr"):
            v = [r[k] for r in rs if r.get(k) is not None and np.isfinite(r[k])]
            s[f"median_{k}"] = float(np.median(v)) if v else np.nan
        out.append(s)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", required=True, choices=("senssmarttech", "ephnogram"))
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default=None, help="per-window CSV (summary JSON beside it)")
    ap.add_argument("-j", "--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--max-per-band", type=int, default=0, help="0 = all valid windows")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="debug: first N windows only")
    args = ap.parse_args()

    wins = (windows_senssmarttech if args.dataset == "senssmarttech" else windows_ephnogram)(args.root)
    if args.limit:
        wins = wins[: args.limit]
    print(f"{len(wins)} windows; stage A (ECG reference) ...", flush=True)
    with ProcessPoolExecutor(args.jobs) as ex:
        a_rows = list(ex.map(stage_a, wins, chunksize=4))
    valid = [(w, a) for w, a in zip(wins, a_rows) if a.get("valid")]
    lags = [a["s1_lag"] for _, a in valid if np.isfinite(a.get("s1_lag", np.nan))]
    lag = float(np.median(lags))
    print(f"valid {len(valid)}/{len(wins)}; reference S1 = R + {lag*1000:.0f} ms", flush=True)

    chosen_a = select([a for _, a in valid], args.max_per_band, args.seed)
    ids = {id(a) for a in chosen_a}
    tasks = [(w, a, lag) for w, a in valid if id(a) in ids]
    print(f"stage B: {len(tasks)} windows x {len(SEGMENTERS)} segmenters ...", flush=True)
    rows: List[Dict] = []
    with ProcessPoolExecutor(args.jobs, initializer=_init_worker) as ex:
        for i, rs in enumerate(ex.map(stage_b, tasks, chunksize=2), 1):
            rows.extend(rs)
            if i % 50 == 0:
                print(f"  {i}/{len(tasks)}", flush=True)

    summary = summarise(rows)
    hdr = f"{'segmenter':<15}{'band':>5}{'win':>5}{'subj':>5}{'beats':>7}" \
          f"{'F1@60':>8}{'F1@100':>8}{'Se@100':>8}{'PPV@100':>8}{'flip':>7}" \
          f"{'sys_pred':>9}{'S2lag':>7}{'S2/S1':>7}{'acHR':>6}"
    print(hdr)
    for s in summary:
        print(f"{s['segmenter']:<15}{s['band']:>5}{s['windows']:>5}{s['subjects']:>5}"
              f"{s['ref_beats']:>7}{s['f1'+str(0.06)]*100:>8.1f}{s['f1'+str(0.1)]*100:>8.1f}"
              f"{s['se'+str(0.1)]*100:>8.1f}{s['ppv'+str(0.1)]*100:>8.1f}"
              f"{s['flip_frac'+str(0.1)]*100:>7.1f}{s['median_pred_systole']*1000:>9.0f}"
              f"{s['median_s2_lag']*1000:>7.0f}{s['median_s2_s1_ratio']:>7.2f}"
              f"{s['median_schmidt_hr']:>6.0f}")

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        fields = sorted({k for r in rows for k in r})
        with open(args.out, "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=fields)
            wr.writeheader()
            wr.writerows(rows)
        a_out = os.path.splitext(args.out)[0] + "_windows.csv"
        a_fields = sorted({k for a in a_rows for k in a if k != "r_peaks"})
        with open(a_out, "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=a_fields, extrasaction="ignore")
            wr.writeheader()
            wr.writerows(a_rows)
        with open(os.path.splitext(args.out)[0] + "_summary.json", "w", encoding="utf-8") as f:
            json.dump({"dataset": args.dataset, "s1_lag_sec": lag, "windows_total": len(wins),
                       "windows_valid": len(valid), "max_per_band": args.max_per_band,
                       "seed": args.seed, "summary": summary}, f, indent=1, default=float)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
