"""Report overlapping manual recording subsets for the unified S1 study."""

import argparse
from pathlib import Path
import re
import sys

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .fit_ablation import CACHE, manual_training
from .summarize_s1_study import read_results, report


def transition_windows(labels, windows):
    """Return the union of 16-interval spans with a 20% change between halves."""
    regions = []
    for start, end in windows:
        beats = labels[(labels >= start) & (labels <= end)]
        if len(beats) < 17:
            continue
        chunks = sliding_window_view(np.diff(beats), 16)
        left, right = (np.median(part, axis=1) for part in np.split(chunks, 2, axis=1))
        for i in np.flatnonzero(np.maximum(left, right) >= 1.2 * np.minimum(left, right)):
            if regions and beats[i] <= regions[-1][1]:
                regions[-1] = (regions[-1][0], beats[i + 16])
            else:
                regions.append((beats[i], beats[i + 16]))
    return regions


def irregular_windows(labels, windows):
    """Both RR intervals of each qualifying change in an irregular span."""
    regions = []
    for start, end in windows:
        beats = labels[(labels >= start) & (labels <= end)]
        if len(beats) < 17:
            continue
        changes = np.flatnonzero(abs(np.diff(np.log(np.diff(beats)))) > np.log(1.25))
        if len(changes) >= 3:
            regions.extend((beats[i], beats[i + 2]) for i in changes)
    return regions


def subgroups(name, fitted, labels, windows):
    """Group whole files. Never use these groups as model inputs."""
    split = "training" if name in fitted else "unseen"
    yield split
    groups = set()
    if re.search("exercise|bike|workout|jogging|運動|运动", name, re.I):
        groups.add("exercise")
    if irregular_windows(labels, windows):
        groups.add("irregular")
    if transition_windows(labels, windows):
        groups.add("transition")
    for group in sorted(groups):
        yield group
        if split == "unseen":
            yield split + "-" + group


def subsets(rows):
    fitted = {p.stem for p in manual_training()}
    for (group, name), scores in rows.items():
        if group != "manual":
            continue
        with np.load(CACHE / group / (name + ".npz")) as d:
            for key in subgroups(name, fitted, d["labels"], d["windows"]):
                yield (key, name), scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    # A recording can be in several groups. Suppress the duplicate pooled row.
    report(dict(subsets(read_results([args.input]))), sys.stdout, include_totals=False)
