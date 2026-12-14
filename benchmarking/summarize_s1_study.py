"""Merge paired study runs and emit per-cohort counts as CSV."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np


def read_results(paths):
    rows = {}
    for path in paths:
        with path.open(encoding="utf8") as stream:
            for line in stream:
                group, name, results = json.loads(line)
                record = rows.setdefault((group, name), {})
                for variant, counts in results.items():
                    if variant in record and record[variant] != counts:
                        raise ValueError(f"Conflicting results for {group}, {name}, {variant}")
                    record[variant] = counts
    if not rows or any(set(r) != set(next(iter(rows.values()))) for r in rows.values()):
        raise ValueError("The variants must cover the same nonempty recording set")
    return rows


def report(rows, output, *, include_totals=True):
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(
        [
            "cohort",
            "files",
            "variant",
            "tolerance_ms",
            "tp",
            "fn",
            "fp",
            "possible_flips",
            "f1_percent",
            "error_delta",
            "files_better",
            "files_worse",
        ]
    )
    groups = sorted({g for g, _ in rows})
    for group in (["all", "physionet", *groups] if include_totals else groups):
        subset = [
            r
            for (g, _), r in rows.items()
            if group == "all" or g == group or (group == "physionet" and g.startswith("training-"))
        ]
        if not subset:
            continue
        base = np.array([r["baseline"] for r in subset])
        for key in sorted(subset[0]):
            current = np.array([r[key] for r in subset])
            if not np.array_equal(current[:, :, :2].sum(2), base[:, :, :2].sum(2)):
                raise ValueError(f"Reference counts changed in {key}")
            delta = (current - base)[:, :, 1:3].sum(2)
            for i, tol in enumerate((100, 60)):
                tp, fn, fp, flips = current[:, i].sum(0)
                writer.writerow(
                    [
                        group,
                        len(subset),
                        key,
                        tol,
                        tp,
                        fn,
                        fp,
                        flips,
                        f"{200 * tp / (2 * tp + fn + fp):.5f}",
                        delta[:, i].sum(),
                        (delta[:, i] < 0).sum(),
                        (delta[:, i] > 0).sum(),
                    ]
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    rows = read_results(args.files)
    if args.verify:
        with args.verify.open(encoding="utf8") as stream:
            final = {(g, w): r for g, w, r in map(json.loads, stream)}
        if final != {k: r["baseline"] for k, r in rows.items()}:
            raise ValueError("End-to-end results differ from baseline")
    report(rows, sys.stdout)
