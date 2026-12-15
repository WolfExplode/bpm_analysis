"""Source checkouts, installed applications and research data have separate roots."""
from pathlib import Path

from benchmarking import datasets
from pcg import analysis


def test_dataset_root_override(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PCG_DATASETS", "external collection")
    assert datasets.dataset_root() == tmp_path / "external collection"
    monkeypatch.delenv("PCG_DATASETS")
    assert datasets.dataset_root() == Path(datasets.__file__).resolve().parents[2] / "cardiology-research-library/Datasets/PCG"


def test_library_location(monkeypatch, tmp_path):
    monkeypatch.delenv("PCG_LIBRARY", raising=False)
    monkeypatch.setattr(analysis, "_REPO_ROOT", tmp_path)
    assert analysis.default_library_dir() == Path.home() / ".pcg/library"
    (tmp_path / "pyproject.toml").touch()
    assert analysis.default_library_dir() == tmp_path / "library"
    monkeypatch.setenv("PCG_LIBRARY", str(tmp_path / "custom"))
    assert analysis.default_library_dir() == tmp_path / "custom"
