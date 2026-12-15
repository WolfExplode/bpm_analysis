"""Experimental single candidate model. Requires the previous frame out-of-fold archive."""

from pathlib import Path
import numpy as np
from .cache_s1_study import CACHE, DEFAULT_PARAMS
from pcg.engine import frame_model, sound_classifier as sc


def unified_features(peaks, env, sr, seeds, probs, spectra):
    times = peaks / float(sr)
    return np.column_stack((sc.sound_features(peaks, env, sr, seeds, probs), sc.phase_features(times, spectra, probs)))


def context_features(peaks, env, sr, seeds, probs, spectra):
    # Recording-level certainty can tell a single model how much to trust the CNN.
    x = unified_features(peaks, env, sr, seeds, probs, spectra)
    times = peaks / float(sr)
    p = sc.peak_features(times, probs)
    summary = np.percentile(p[:, :2], [25, 50, 75, 90], axis=0).ravel()
    return np.column_stack(
        (
            x,
            np.broadcast_to(summary, (len(x), len(summary))),
            frame_model.recording_evidence(times, spectra, probs),
        )
    )


def manual_training():
    # Some file names changed after training. Match frame count plus
    # aligned out-of-fold predictions, fail on ambiguous assignments.
    candidates = {}
    for p in sorted((CACHE / "manual").glob("*.npz")):
        probs = np.load(p)["probs"]
        candidates.setdefault(len(probs), []).append((p, probs[:, 1]))
    files = {}
    with np.load("outputs/frame_model/oof.npz") as data:
        for i, name in enumerate(data["names"]):
            q = data[f"p{i}"]
            hits = [p for p, a in candidates[len(q)] if np.corrcoef(q[:, 1], a)[0, 1] > 0.6]
            expected = " ".join(Path(name).name.split("_manual_state")[0].split())
            if len(hits) > 1:
                hits = [p for p in hits if " ".join(p.stem.split()) == expected]
            if len(hits) != 1 or hits[0] in files:
                raise ValueError(f"Cannot align {name}")
            files[hits[0]] = q
    return files


def training_candidates(path, q, reference=None):
    with np.load(path) as data:
        d = dict(data)
    if reference is not None:
        d["labels"], d["windows"] = reference
    sr, raw, env = int(d["sr"]), d["raw"], d["env"]
    probs = d["probs"] if q is None else q
    extra = sc.frame_candidates(raw, env, sr, probs, DEFAULT_PARAMS["s1_frame_candidate_threshold"])
    peaks = np.union1d(raw, extra)
    times = peaks / sr
    y = np.zeros(len(peaks), dtype=int)
    for center in d["labels"]:
        i = np.argmin(abs(times - center))
        if abs(times[i] - center) <= 0.09:
            y[i] = 1
    valid = np.zeros(len(y), dtype=bool)
    for start, end in d["windows"]:
        valid |= (times >= start) & (times <= end)
    return d, peaks, probs, valid, y


def training_rows(path, q, features=unified_features):
    d, peaks, probs, valid, y = training_candidates(path, q)
    return [
        features(peaks, d["env"], int(d["sr"]), seeds, probs, d["spec"])[valid] for seeds in (d["first"], peaks[:0])
    ] + [y[valid]]


def context_model():
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(
        max_iter=350,
        max_leaf_nodes=23,
        max_depth=6,
        min_samples_leaf=35,
        learning_rate=0.09,
        l2_regularization=2,
        early_stopping=False,
        random_state=42,
    )


if __name__ == "__main__":
    from training.train_s1_classifier import fit_model, export_model
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", action="store_true")
    args = parser.parse_args()
    files = manual_training()
    print(len(files), "manual training files", flush=True)
    (CACHE / "fitted.txt").write_text("".join(p.stem + "\n" for p in files), encoding="utf8")
    files.update({p: None for p in sorted((CACHE / "fit").glob("*.npz"))})
    if args.context:
        seeded, raw, y = zip(*(training_rows(p, q, context_features) for p, q in files.items()))
        for key, x in (("context", seeded), ("independent_context", raw)):
            model = context_model()
            model.fit(np.vstack(x), np.concatenate(y))
            export_model(model, CACHE / (key + ".npz"))
        raise SystemExit(0)
    seeded, raw, y = zip(*(training_rows(p, q) for p, q in files.items()))
    for key, x in (("unified", seeded), ("independent", raw)):
        export_model(fit_model(x, y), CACHE / (key + ".npz"))
        print(key, sum(map(len, y)), flush=True)
