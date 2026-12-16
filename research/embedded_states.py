"""Compare the same temporal CNN with and without the frozen acoustic CNN's hidden activations."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from pcg.engine import frame_model as fm
from . import temporal_states as temporal
from . import unified_partial as base
from . import state_baseline as state
from .noise_study import fp

OUT = Path("outputs/embedded_states")
MODELS = ("embedded", "masked")


def encode(spec):
    weights = base.load("frames")
    hidden = fm.frame_embeddings(spec, weights)
    probs = fm.frame_probabilities_from_embeddings(hidden, weights)
    # Normalize the vector at each time independently of recording length and labels.
    hidden /= np.sqrt(np.mean(hidden**2, axis=1, keepdims=True) + 1e-6)
    return np.column_stack((temporal.features(probs), hidden))


def training_data():
    for path, manual, ref in base.sources():
        with np.load(path) as d:
            x = encode(d["spec"])
        spans = fp.manual._load_annotation_states(ref) if manual else fp.circor.load_tsv(ref)
        yield x, base.frame_targets(spans, len(x), manual)


def train():
    rows = list(training_data())
    for name in MODELS:
        if name == "masked":
            for x, _ in rows:
                x[:, 6:] = 0
        temporal.fit(name, rows, temporal.DILATIONS["temporal"], OUT)


@lru_cache(None)
def load(name):
    with np.load(OUT / f"{name}.npz") as z:
        return dict(z)


def refine(x, name="embedded"):
    if name == "masked":
        x = x.copy()
        x[:, 6:] = 0
    return fm.predict_frames(x, load(name))


def analyze(wav, name="embedded"):
    spec = state.spectrum(wav)
    return state.states(refine(encode(spec), name)) if len(spec) else []


def predictions(spec, probs):
    x = encode(spec)
    results = {name: state.centers(state.states(refine(x, name))) for name in MODELS}
    results["temporal"] = state.centers(state.states(temporal.refine(x[:, :3])))
    return results


if __name__ == "__main__":
    train()
