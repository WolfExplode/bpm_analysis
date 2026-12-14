"""Cache the inputs to S1 decoding, including alternative heuristic seeds."""

import argparse
import logging
import multiprocessing as mp
import random
from pathlib import Path
from time import perf_counter

from .adapters.pcg_library import ROOT, challenge, challenge_spans, circor, pascal
from . import run_benchmark as manual
from pcg.engine import run
from pcg.engine.config import DEFAULT_PARAMS
import numpy as np

CACHE = Path("outputs/s1_study")


def recordings():
    files = circor.collect_recordings(circor.DEFAULT_ROOT)
    random.Random(0).shuffle(files)
    subjects = {Path(w).stem.split("_")[0] for w, _ in files[:1000]}
    for i, (wav, tsv) in enumerate(files):
        if i < 1000 or Path(wav).stem.split("_")[0] not in subjects:
            yield "fit" if i < 1000 else "circor", Path(wav), tsv
    yield from pascal(ROOT / "pascal-chs-2011")
    yield from reversed(list(challenge(ROOT / "physionet-challenge-2016")))
    for _, wav, ann in manual._collect_labeled_wav_files("inputs"):
        yield "manual", Path(wav), ann


def extract(task):
    group, wav, ref = task
    hint = None
    if group == "manual":
        spans = manual._load_annotation_states(ref)
        hint = manual._extract_start_bpm(wav.name)
        slack = manual.UNSCORED_SLACK_SEC
        windows = circor.labeled_windows([(a - slack, b + slack, k) for a, b, k in spans if k != "noisy"])
    elif group.startswith("set_"):
        spans, windows = [], []
    else:
        spans = challenge_spans(ref) if group.startswith("training") else circor.load_tsv(ref)
        windows = circor.labeled_windows(spans)
    labels = ref if group.startswith("set_") else circor.s1_centers(spans)
    if not labels:
        return False
    params = DEFAULT_PARAMS.copy()
    start = perf_counter()
    band, sr, floor, troughs, inverse, clean, audio = run.preprocess_audio(str(wav), params, None)
    env = clean if clean is not None else band
    noise = run.compute_noise_event_segments(inverse, sr, params) if inverse is not None else []
    t0 = perf_counter()
    bpm, peak, recovery, anchor, curve, seed, candidates = run._run_pass1(
        env, sr, params, floor, troughs, hint
    )
    prior = (
        run._build_pass1_bpm_prior(np.asarray(curve["curve_times"]), np.asarray(curve["curve_bpm"]))
        if curve
        else None
    )
    t1 = perf_counter()
    classifier = run.PeakClassifier(env, sr, params, bpm, floor, troughs, peak, recovery, prior, candidates)
    t2 = perf_counter()
    first, raw, data = classifier.classify_peaks()
    t3 = perf_counter()
    probs, spec = run.analyse_frames(audio, sr)
    t4 = perf_counter()
    naive, raw2, other = run.PeakClassifier(
        env, sr, params, hint, floor, troughs, None, None
    ).classify_peaks()
    assert np.array_equal(raw, raw2)
    dest = CACHE / group
    dest.mkdir(parents=True, exist_ok=True)
    np.savez(
        dest / (wav.name + ".npz"),
        env=env,
        sr=sr,
        raw=raw,
        first=first,
        pairs=data.get("s1_s2_pairs", []),
        anchor=anchor,
        anchor_pairs=seed.get("s1_s2_pairs", []),
        naive=naive,
        naive_pairs=other.get("s1_s2_pairs", []),
        probs=probs,
        spec=spec,
        noise=[(s["start"], s["end"]) for s in noise],
        labels=labels,
        windows=windows,
        timing=[t0 - start, t1 - t0, t2 - t1, t3 - t2, t4 - t3],
    )
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    jobs = list(recordings())
    assert len({(g, w.name) for g, w, _ in jobs}) == len(jobs)
    jobs.sort(
        key=lambda t: 0 if t[0] == "manual" else 1 if t[0].startswith("set") or t[0] == "training-f" else 2
    )
    with mp.Pool(args.workers, initializer=logging.disable, initargs=(logging.WARNING,)) as pool:
        print(sum(pool.imap_unordered(extract, jobs, chunksize=2)), "labeled of", len(jobs))
