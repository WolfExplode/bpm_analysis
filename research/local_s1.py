"""Train a seed-free S1 model using local frame timing and acoustic context."""

import numpy as np
from pcg.engine import frame_model as fm, sound_classifier as sc
from .fit_ablation import CACHE, manual_training, training_candidates


def local_features(peaks, env, sr, seeds, probs, spectra):
    """Describe timing relative to neighboring frame peaks of each sound type."""
    times = peaks / float(sr)
    x = sc.sound_features(peaks, env, sr, peaks[:0], probs)
    phase = sc.phase_features(times, spectra, probs)
    frames = np.rint(times * fm.FRAME_RATE).astype(int)
    near = np.clip(frames[:, None] + np.arange(-2, 3), 0, len(spectra) - 1)
    shape = spectra[near].mean(axis=1)
    features = [x, phase]
    for kind in (1, 2):
        anchors = fm.find_peaks(probs[:, kind], height=0.5, distance=16)[0]
        if len(anchors) < 2:
            features.append(np.full((len(times), 14), np.nan))
            continue
        positions = anchors.searchsorted(frames)
        around = np.clip(positions[:, None] + np.arange(-6, 6), 0, len(anchors) - 1)
        gaps = np.diff(anchors[around], axis=1)
        period = np.median(gaps, axis=1)
        spread = np.median(abs(gaps - period[:, None]), axis=1)
        features.extend([period, spread])
        centres = spectra[np.clip(anchors[:, None] + np.arange(-2, 3), 0, len(spectra) - 1)].mean(axis=1)
        for sign in (-1, 1):
            idx = anchors.searchsorted(frames + sign * 10) - int(sign < 0)
            idx = np.clip(idx, 0, len(anchors) - 1)
            other = np.clip(idx + sign, 0, len(anchors) - 1)
            delay = sign * (anchors[idx] - frames)
            interval = sign * (anchors[other] - anchors[idx])
            features.extend(
                [
                    delay,
                    interval,
                    delay - period,
                    delay - interval,
                    probs[anchors[idx], kind],
                    np.mean(abs(shape - centres[idx]), axis=1),
                ]
            )
    for sign in (-1, 1):
        pos = np.clip(frames[:, None] + sign * np.arange(5, 16), 0, len(probs) - 1)
        features.append(probs[pos, 1:].max(axis=1))
    return np.column_stack(features)


def adaptive_features(peaks, env, sr, seeds, probs, spectra):
    """Contrast local and whole-recording templates without heuristic seeds."""
    x = local_features(peaks, env, sr, seeds, probs, spectra)
    t = peaks / sr
    frames = np.rint(t * fm.FRAME_RATE).astype(int)

    def sample(f):
        return spectra[np.clip(f[:, None] + np.arange(-3, 4), 0, len(spectra) - 1)].mean(axis=1)

    centre = sample(frames)
    templates = []
    for kind in (1, 2):
        anchors = fm.find_peaks(probs[:, kind], height=0.75, distance=16)[0]
        if len(anchors) < 3:
            return np.column_stack([x, np.full((len(t), 12), np.nan)])
        shape = sample(anchors)
        pos = anchors.searchsorted(frames)
        indices = np.clip(pos[:, None] + np.arange(-6, 6), 0, len(shape) - 1)
        templates.append((np.median(shape, axis=0), np.median(shape[indices], axis=1)))
    features = [x]
    for a, b in zip(*templates):
        diff = a - b
        norm = np.sum(diff**2, axis=-1)
        project = np.sum((centre - (a + b) / 2) * diff, axis=1)
        features.extend(
            [project, project / (norm + 1), np.mean(abs(centre - a), axis=1), np.mean(abs(centre - b), axis=1)]
        )
        for step in (-1, 1):
            other = np.clip(np.arange(len(t)) + step, 0, len(t) - 1)
            features.append((project - project[other]) / (norm + 1))
    return np.column_stack(features)


# Relative weights for manual out-of-fold, manual in-sample and CirCor rows.
MODELS = {
    "pure": (3, 0, 1),
    "adapt": (2, 5, 1),
    "mixed": (1, 1, 1),
    "tempo": (1, 3, 1),
    "shift": (1, 7, 2),
    "tempooof": (1, 0, 1),
}


def change_weights(times, ref):
    """Give nearby changes in reference log RR up to five times the weight at fit time."""
    if len(ref) < 4:
        return np.ones(len(times))
    change = np.abs(np.diff(np.log(np.diff(ref))))
    pos = np.clip(ref[1:-1].searchsorted(times)[:, None] + np.arange(-2, 2), 0, len(change) - 1)
    return 1 + np.clip(change[pos].max(axis=1) * 10, 0, 4)


def examples(path, q, source):
    d, peaks, probs, valid, y = training_candidates(path, q)
    sr = int(d["sr"])
    x = adaptive_features(peaks, d["env"], sr, peaks[:0], probs, d["spec"])
    weight = change_weights(peaks[valid] / sr, d["labels"]) if source != 2 else np.ones(valid.sum())
    return x[valid], y[valid], np.full(valid.sum(), source), weight


def train():
    from training.train_s1_classifier import export_model
    from sklearn.ensemble import HistGradientBoostingClassifier

    files = manual_training()
    tasks = (
        [(p, q, 0) for p, q in files.items()]
        + [(p, None, 1) for p in files]
        + [(p, None, 2) for p in sorted((CACHE / "fit").glob("*.npz"))]
    )
    rows = [examples(*task) for task in tasks]
    x, y, source, weights = map(np.concatenate, zip(*rows))
    for key, wt in MODELS.items():
        tempo = key in ("tempo", "shift", "tempooof")
        w = np.array(wt)[source]
        if tempo:
            w = w * weights
        use = w > 0
        model = HistGradientBoostingClassifier(
            max_iter=240 if tempo else 300,
            max_leaf_nodes=23,
            max_depth=6,
            min_samples_leaf=25,
            learning_rate=0.09,
            l2_regularization=2,
            early_stopping=False,
            random_state=42,
        )
        model.fit(x[use], y[use], sample_weight=w[use])
        export_model(model, CACHE / (key + ".npz"))


if __name__ == "__main__":
    train()
