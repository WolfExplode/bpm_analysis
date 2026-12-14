"""Train the supplemental phase classifier on CirCor.

From the repository root run python -m benchmarking.train_phase_model.
Requires scikit-learn for fitting. Inference uses only the exported arrays.
"""
import argparse
import logging
import multiprocessing
import random
from pathlib import Path
from unittest.mock import patch

from .adapters import circor
from .train_s1_classifier import export_model, fit_model
from pcg.engine import sound_classifier
from pcg.engine.phase_model import phase_features
import numpy as np


def split_recordings(root):
    """Reserve every recording of subjects absent from the training sample."""
    recordings = circor.collect_recordings(root)
    random.Random(0).shuffle(recordings)
    train = recordings[:1000]
    subjects = {Path(wav).stem.split("_")[0] for wav, _ in train}
    test = [(wav, labels) for wav, labels in recordings
            if Path(wav).stem.split("_")[0] not in subjects]
    return train, test


def labeled_candidates(times, features, spans):
    """Assign each S1 to its nearest candidate and exclude unannotated time."""
    mask = np.zeros(len(times), dtype=bool)
    for start, end in circor.labeled_windows(spans):
        mask |= (times >= start) & (times <= end)
    targets = np.zeros(len(times), dtype=int)
    for center in circor.s1_centers(spans):
        nearest = np.argmin(np.abs(times - center))
        if abs(times[nearest] - center) <= 0.09:
            targets[nearest] = 1
    return features[mask], targets[mask]


def training_row(task):
    wav, labels = task
    spans = circor.load_tsv(labels)
    rows = []

    def collect(times, spectra, probabilities, scores):
        features = phase_features(times, spectra, probabilities)
        rows.append(labeled_candidates(times, features, spans))
        return scores

    # Use the production candidate generator without requiring a trained phase model.
    with patch.object(sound_classifier, "_combine_phase_scores", collect):
        result = circor.run_analysis(wav, circor._params(), None)
    if not result.ok or len(rows) != 1:
        raise ValueError(f"Unable to extract one candidate sequence for {wav}")
    return rows[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=circor.DEFAULT_ROOT)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path, default=Path("pcg/engine/phase_model.npz"))
    args = parser.parse_args()
    training, held_out = split_recordings(args.root)
    if len(training) != 1000 or not held_out:
        parser.error("Expected the complete CirCor training_data directory")
    print(f"{len(training)} training files, {len(held_out)} from unseen subjects")
    with multiprocessing.Pool(args.workers, initializer=logging.disable, initargs=(logging.WARNING,)) as pool:
        features, labels = zip(*pool.map(training_row, training))
    export_model(fit_model(features, labels), args.output)
