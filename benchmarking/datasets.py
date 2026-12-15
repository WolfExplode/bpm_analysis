"""Shared public dataset locations. CLI arguments take precedence over these defaults."""
import os
from pathlib import Path


def dataset_root() -> Path:
    override = os.environ.get("PCG_DATASETS")
    if override:
        return Path(override).expanduser().resolve()
    return Path(__file__).resolve().parents[2] / "cardiology-research-library" / "Datasets" / "PCG"


ROOT = dataset_root()
CIRCOR_ROOT = ROOT / "circor-digiscope-1.0.3"
CIRCOR_TRAINING = CIRCOR_ROOT / "training_data"
PHYSIONET_2016 = ROOT / "physionet-challenge-2016"
