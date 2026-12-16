"""Direct three-state acoustic baseline. No peak selection, pairing, timing prior or state repair."""

from pathlib import Path

import numpy as np

from pcg.engine import frame_model as fm


def states(probs):
    """Return (start frame, exclusive end frame, class) for every contiguous argmax run."""
    if probs.ndim != 2 or probs.shape[1] != len(fm.CLASSES):
        raise ValueError("Expected one probability per frame and class")
    labels = probs.argmax(axis=1)
    edges = np.r_[0, np.flatnonzero(np.diff(labels)) + 1, len(labels)]
    if not len(labels):
        return []
    return [(int(a), int(b), fm.CLASSES[labels[a]]) for a, b in zip(edges, edges[1:])]


def centers(timeline):
    """Frame i is centered at i / FRAME_RATE, including for single-frame runs."""
    return tuple(
        np.asarray([(a + b - 1) / (2 * fm.FRAME_RATE) for a, b, label in timeline if label == sound])
        for sound in ("S1", "S2")
    )


def spectrum(wav):
    """Run production audio preprocessing without downstream detection."""
    from pcg.engine.audio_preprocessing import preprocess_audio
    from pcg.engine.config import DEFAULT_PARAMS

    _, sr, _, _, _, _, audio = preprocess_audio(str(Path(wav)), dict(DEFAULT_PARAMS), None)
    return fm.frame_inputs(audio, sr)


def probabilities(wav, weights=None):
    spec = spectrum(wav)
    if not len(spec):
        return np.empty((0, len(fm.CLASSES)), np.float32)
    probs = fm.predict_frames(spec, weights)
    if probs is None:
        raise ValueError("Missing frame model")
    return probs


def analyze(wav, weights=None):
    return states(probabilities(wav, weights))
