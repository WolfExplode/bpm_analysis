"""Compare one candidate classifier and directional timing against the production S1 detector."""

from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter1d

from . import frame_prior as fp
from .local_s1_groups import transition_windows
from .fit_ablation import CACHE, context_features, context_model, manual_training, training_candidates
from pcg.engine import frame_model as fm, sound_classifier as sc


def train(output=CACHE / "transition.npz"):
    """Use live manual labels with the original out-of-fold frame predictions."""
    from training.train_s1_classifier import export_model

    refs = {Path(w).name: a for _, w, a in fp.manual._collect_labeled_wav_files("inputs")}
    files = manual_training()
    files.update({p: None for p in sorted((CACHE / "fit").glob("*.npz"))})
    rows, targets = [], []
    for path, q in files.items():
        ref = fp.references(refs[path.stem]) if q is not None else None
        d, peaks, probs, valid, y = training_candidates(path, q, ref)
        x = context_features(peaks, d["env"], int(d["sr"]), peaks[:0], probs, d["spec"])
        rows.append(x[valid])
        targets.append(y[valid])
    model = context_model()
    model.fit(np.vstack(rows), np.concatenate(targets))
    export_model(model, output)


def directional_prior(times, probs):
    """Use the local period 1.5 seconds into each side to project that neighbor."""
    frames = np.clip(np.rint(times * fm.FRAME_RATE).astype(int), 0, len(probs) - 1)
    ticks, rr = fp.local_period(probs)
    valid = rr > 0
    result = np.zeros((len(times), 2))
    if valid.any():
        near = maximum_filter1d(probs[:, 1:3], 9, axis=0)
        for sign in (-1, 1):
            period = np.interp(frames + sign * 1.5 * fm.FRAME_RATE, ticks[valid], rr[valid])
            projected = frames + sign * np.rint(period).astype(int)
            inside = (projected >= 0) & (projected < len(probs))
            result[inside] += near[projected[inside]]
    return result.T / 2


def center(first, raw, sr):
    """Split the difference between a frame-only proposal and a close envelope peak."""
    if not len(raw):
        return first
    j = raw.searchsorted(first)
    a, b = raw[np.maximum(j - 1, 0)], raw[np.minimum(j, len(raw) - 1)]
    near = np.where(abs(first - a) < abs(first - b), a, b)
    return np.where(abs(first - near) < 0.09 * sr, (first + near) // 2, first)


VARIANTS = ("single", "symmetric", "directional", "combined", "centered", "positive")


def detect(raw, env, sr, probs, spec, variants):
    if probs is None or not len(probs):
        raise ValueError("The experiment requires the frame model")
    threshold = fp.DEFAULT_PARAMS["s1_frame_candidate_threshold"]
    peaks = np.union1d(raw, sc.frame_candidates(raw, env, sr, probs, threshold))
    if not len(peaks):
        for name in variants:
            yield name, peaks, []
        return
    times = peaks / sr
    x = context_features(peaks, env, sr, peaks[:0], probs, spec)
    scores = sc._tree_scores(x, fp.study_model("transition"))
    _, support, opposition = fp.frame_seeds(peaks, sr, probs)
    first, second = directional_prior(times, probs)
    priors = dict(
        single=0,
        symmetric=support - opposition,
        directional=first - second,
        combined=first - second + support,
        positive=2 * first,
    )
    for name in variants:
        prior = priors["combined" if name == "centered" else name]
        selected = peaks[sc._decode_cycles(times, scores + prior)]
        if name in ("centered", "positive"):
            selected = center(selected, raw, sr)
        yield name, selected, fp.frame_pairs(selected, raw, sr, probs)


def summarize(full, regions, output, *, irregular=None):
    """Append live manual subsets and transition windows to the full study report."""
    import io
    from .local_s1_groups import subgroups
    from .summarize_s1_study import read_results, report

    rows = read_results([Path(full)])
    windows = {"transition": read_results([Path(regions)])}
    if irregular:
        windows["irregular"] = read_results([Path(irregular)])
    manual = {key for key in rows if key[0] == "manual"}
    for scores in windows.values():
        if set(scores) != manual or any(rows[k].keys() != scores[k].keys() for k in manual):
            raise ValueError("Window scores must cover the same manual recordings and variants")
    refs = {Path(w).name: a for _, w, a in fp.manual._collect_labeled_wav_files("inputs")}
    fitted = {p.stem for p in manual_training()}
    subsets = {}
    for group, name in manual:
        scores = rows[group, name]
        for cohort in subgroups(name, fitted, *fp.references(refs[name])):
            subsets[cohort, name] = scores
            kind = cohort.removeprefix("unseen-")
            if kind in windows:
                subsets[cohort + "-windows", name] = windows[kind][group, name]
        if not name.startswith("0336-Vian"):
            subsets["manual-without-0336", name] = scores
    extra = io.StringIO()
    report(subsets, extra, include_totals=False)
    with Path(output).open("w", encoding="utf8", newline="") as stream:
        report(rows, stream)
        stream.write(extra.getvalue().split("\n", 1)[1])


if __name__ == "__main__":
    fp.benchmark(VARIANTS, detect, __doc__, transition_windows)
