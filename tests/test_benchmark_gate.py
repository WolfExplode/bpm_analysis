"""Regression checks for the structural benchmark and its parameter overrides."""
import json

import pytest

from benchmarking import state_invariants as gate
from benchmarking.params import benchmark_params
from pcg.engine.config import DEFAULT_PARAMS


def test_worker_overrides_are_independent(monkeypatch):
    monkeypatch.setenv("BENCH_PARAM_OVERRIDES", " a=true, b=2.5, c=tag, ,=ignored")
    monkeypatch.setenv("STATE_PARAM_OVERRIDES", "a=False")
    assert benchmark_params() == {**DEFAULT_PARAMS, "a": True, "b": 2.5, "c": "tag"}
    assert benchmark_params("STATE_PARAM_OVERRIDES") == {**DEFAULT_PARAMS, "a": False}
    assert "a" not in DEFAULT_PARAMS


@pytest.mark.parametrize("errors, defects, expected", [(0, 0, 0), (1, 0, 0), (2, 0, 1), (0, 1, 1)])
def test_gate_counts_failures_and_defects(tmp_path, monkeypatch, errors, defects, expected):
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps({"aggregate": {"totals": {}, "n_files": 3}, "errors": 1}))
    metrics = dict.fromkeys(gate._METRICS, 0)
    metrics["swap_mismatches"] = defects
    results = iter([None] * errors + [metrics] * (3 - errors))
    monkeypatch.setattr(gate, "_metrics_for_file", lambda *_: next(results))
    monkeypatch.setattr(gate, "_collect_wavs", lambda _: ["a.wav", "b.wav", "c.wav"])
    assert gate.main(["-j", "1", "--baseline", str(baseline)]) == expected


@pytest.mark.parametrize("args", [[], ["--write-baseline"]])
def test_all_failed_run_cannot_pass_or_replace_baseline(tmp_path, monkeypatch, args):
    baseline = tmp_path / "baseline.json"
    baseline.write_text("original")
    monkeypatch.setattr(gate, "_collect_wavs", lambda _: ["a.wav"])
    monkeypatch.setattr(gate, "_metrics_for_file", lambda *_: None)
    assert gate.main(["-j", "1", "--baseline", str(baseline), *args]) == 2
    assert baseline.read_text() == "original"


def test_report_cannot_overwrite_baseline(tmp_path):
    baseline = tmp_path / "baseline.json"
    baseline.write_text("original")
    with pytest.raises(SystemExit) as exc:
        gate.main(["--baseline", str(baseline), "--json", str(baseline)])
    assert exc.value.code == 2
    assert baseline.read_text() == "original"
