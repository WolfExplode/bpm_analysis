"""Build cached ground-truth + native timelines for paired Huo 2026 benchmarks.

Covers three evaluation corpora:
  - PhysioNet/CinC Challenge 2016 (all hand-corrected recordings, with Normal/Abnormal metadata)
  - CirCor DigiScope v1.0.3 (subject-held-out `circor` split + remaining `circor_other`, with Murmur metadata)
  - Consumer PCG `inputs/` (all human-verified `.annotation.json` recordings, grouped by Difficulty)
"""

from __future__ import annotations

import csv
import json
import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

from benchmarking.adapters import circor, pcg_library
from benchmarking.datasets import CIRCOR_ROOT, CIRCOR_TRAINING, PHYSIONET_2016
from pcg import annotation
from pcg.engine import run_analysis
from pcg.engine.config import DEFAULT_PARAMS

OUT = Path("outputs/huo2026")
NATIVE = OUT / "native.jsonl"
INPUTS_NATIVE = OUT / "inputs_native.jsonl"


def load_physionet_labels(root: Path = PHYSIONET_2016) -> Dict[str, str]:
    """Map PhysioNet 2016 recording stem -> 'normal' or 'abnormal' from REFERENCE.csv."""
    labels: Dict[str, str] = {}
    for ref in sorted(root.glob("training-*/REFERENCE.csv")):
        with ref.open(encoding="utf-8") as f:
            for row in csv.reader(f):
                if len(row) >= 2:
                    labels[row[0].strip()] = "abnormal" if row[1].strip() == "1" else "normal"
    return labels


def load_circor_murmurs(root: Path = CIRCOR_ROOT) -> Dict[str, str]:
    """Map CirCor subject ID -> 'Present', 'Absent', or 'Unknown' from training_data.csv."""
    csv_path = root / "training_data.csv"
    murmurs: Dict[str, str] = {}
    if not csv_path.exists():
        return murmurs
    with csv_path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            pid = row.get("Patient ID", "").strip()
            if pid:
                murmurs[pid] = row.get("Murmur", "Unknown").strip()
    return murmurs


def public_recordings() -> Iterator[Tuple[str, Path, Path]]:
    held = set(circor.split_recordings(CIRCOR_TRAINING)[1])
    for wav, tsv in circor.collect_recordings(CIRCOR_TRAINING):
        yield ("circor" if (wav, tsv) in held else "circor_other", Path(wav), Path(tsv))
    for _, wav, mat in pcg_library.challenge(PHYSIONET_2016):
        yield ("physionet", wav, mat)


def consumer_recordings(inputs_dir: Path = Path("inputs")) -> Iterator[Tuple[str, Path, Path]]:
    for ann_path in sorted(inputs_dir.rglob(f"*{annotation.SUFFIX}")):
        wav_path = ann_path.with_name(ann_path.name[: -len(annotation.SUFFIX)] + ".wav")
        if not wav_path.exists():
            continue
        difficulty = ann_path.parent.name
        yield (difficulty, wav_path, ann_path)


def _extract_public(task: Tuple[str, Path, Path]) -> Dict:
    logging.disable(logging.WARNING)
    group, wav, labels = task
    spans = pcg_library.challenge_spans(labels) if group == "physionet" else circor.load_tsv(labels)
    row = dict(group=group, wav=str(wav), spans=spans, native=[])
    if not circor.s1_centers(spans):
        return dict(row, skip="no S1")
    result = run_analysis(str(wav), DEFAULT_PARAMS, None)
    if result.ok:
        sr = DEFAULT_PARAMS["preprocess_target_sample_rate"]
        row["native"] = [
            (a / sr, b / sr, k)
            for a, b, k, _ in result.analysis_data["pass3_state_boundaries"]
            if k in ("S1", "S2")
        ]
    return row


def _extract_consumer(task: Tuple[str, Path, Path]) -> Dict:
    logging.disable(logging.WARNING)
    difficulty, wav, ann_path = task
    ann = annotation.load(str(ann_path))
    # Keep S1/S2 spans and record noisy/no_heartbeat exclusion windows
    spans: List[Tuple[float, float, str]] = [
        (s.start, s.end, s.kind) for s in ann.spans if s.kind in (annotation.S1, annotation.S2)
    ]
    excluded: List[Tuple[float, float]] = [
        (s.start, s.end) for s in ann.spans if s.kind in (annotation.NOISY, annotation.NO_HEARTBEAT)
    ]
    row = dict(
        group="inputs",
        difficulty=difficulty,
        wav=str(wav),
        spans=spans,
        excluded=excluded,
        duration_sec=ann.duration_sec,
        native=[],
    )
    if len([s for s in spans if s[2] == "S1"]) < 3:
        return dict(row, skip="<3 S1")
    result = run_analysis(str(wav), DEFAULT_PARAMS, None)
    if result.ok:
        sr = DEFAULT_PARAMS["preprocess_target_sample_rate"]
        row["native"] = [
            (a / sr, b / sr, k)
            for a, b, k, _ in result.analysis_data["pass3_state_boundaries"]
            if k in ("S1", "S2")
        ]
    return row


def build_public(workers: int = 8) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = NATIVE.with_suffix(".tmp")
    with ProcessPoolExecutor(workers) as pool, tmp.open("w", encoding="utf-8") as out:
        for row in pool.map(_extract_public, public_recordings(), chunksize=4):
            print(json.dumps(row), file=out)
    tmp.replace(NATIVE)


def build_inputs(workers: int = 4) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = INPUTS_NATIVE.with_suffix(".tmp")
    with ProcessPoolExecutor(workers) as pool, tmp.open("w", encoding="utf-8") as out:
        for row in pool.map(_extract_consumer, consumer_recordings(), chunksize=2):
            print(json.dumps(row), file=out)
    tmp.replace(INPUTS_NATIVE)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--public", action="store_true", help="Build PhysioNet 2016 + CirCor cache")
    ap.add_argument("--inputs", action="store_true", help="Build consumer inputs/ cache")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if args.public or not args.inputs:
        build_public(args.workers)
    if args.inputs:
        build_inputs(min(args.workers, 4))
