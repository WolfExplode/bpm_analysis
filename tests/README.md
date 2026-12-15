# Tests

Fast, deterministic unit tests — no real recordings, no FFmpeg, offscreen Qt. They guard the
math/logic that algorithm tuning and refactors are most likely to silently break, and the
file formats and editing rules of the workspace.

Run:

```bash
python -m pip install -e ".[dev]"
python -m pytest
```

## Coverage

| File | Module under test | What it pins down |
|------|-------------------|-------------------|
| `test_benchmark_gate.py` | `benchmarking.state_invariants`, `benchmarking.params` | failed analyses, baseline protection, parameter overrides |
| `test_issues_panel.py` | `app.issues_panel` | filter persistence, issue navigation and list overflow |
| `test_engine_boundary.py`   | `pcg/engine`        | engine files import only the engine (relative) and third-party compute packages; importing `pcg.engine` loads no `pcg.*` app module and no UI/output package |
| `test_no_param_drift.py`    | whole repo          | parameters are read with `param(params, key)`, never `params.get(key, <literal>)` |
| `test_paths.py` | `benchmarking.datasets`, `analysis` | dataset and analysis library defaults and overrides |
| `test_config.py`            | `engine.config`     | param schema, `validate_params` warns once per unknown key, `param` fallback |
| `test_engine.py`            | `engine.run`        | single native run on gate failure with legacy settings |
| `test_time_utils.py`        | `engine.time_utils` | fixed-epoch datetime, dense grid edge cases, linear raster interp/extrap |
| `test_peak_utils.py`        | `engine.peak_utils` | `PeakType` classification, prominence math, scalar vs vectorized cache parity |
| `test_peak_label_scores.py` | `engine.peak_label_scores` | label-mass clipping and S2-hint logic |
| `test_detector_inputs.py` | `engine.classifier` | Shared candidates, pair ordering, score propagation, timing and prominence histories, and noise runs |
| `test_confidence_engine.py` | `engine.confidence_engine` | interval expectations and pairing-confidence lenses |
| `test_hrv.py`               | `engine.hrv`        | MAD outlier masks, duration clamps, windowed RMSSD/SDNN |
| `test_noise_segments.py`    | `engine.noise_segments` | HF noise-segment detection and interval merging |
| `test_correction.py`, `test_phase_decision.py` | `engine.correction`, `engine.phase_decision` | Pass 3 helpers and the phase-subset DP |
| `test_viterbi.py`           | `research.viterbi`    | log-domain decode, forbidden transitions, emission/transition normalization |
| `test_frame_model.py`       | `engine.frame_model` | 10 ms frame inputs are gain invariant, NumPy dilated convolution and inference match PyTorch (skipped without torch), per-candidate features are missing without a model, frame S1 peaks |
| `test_sound_classifier.py`  | `engine.sound_classifier` | phase-reversal pair rebuild, gain invariance, frame-model candidates only where no envelope candidate exists, capped frame evidence |
| `test_run_benchmark.py`     | `benchmarking.run_benchmark` | predictions in noisy or unlabelled time are unscored, not extra |
| `test_ephnogram_frames.py`  | `training.ephnogram_frames` | ECG-derived frame labels: S1/S2 at R-peak lags, ignored timing margins and irregular cycles, implausible template timing rejected |
| `test_audio_preprocessing.py` | `engine.audio_preprocessing` | centered moving average (bit-exact vs pandas), sparse-trough interpolation, rolling quantile |
| `test_state_overlap.py`, `test_coverage_detector.py`, `test_state_sequence.py`, `test_peak_state_mismatch.py` | `engine.defects.*` | the four invariant checks behind Defects |
| `test_analysis_file.py`     | `pcg.analysis`, `pcg.recording`, `engine.traces` | Analysis zip round trip, staleness (params / engine code, not run settings), library paths, Trace validation / shifting / windowing, fingerprint stable across rename and WAV↔FLAC but not trimming, fingerprint cache, channel extraction, protected folders |
| `test_annotation.py`        | `pcg.annotation`    | every edit keeps spans sorted and non-overlapping (incl. 2000 random edits), seeding/clipping from algorithm states, replace-region, BPM from S1 (Noisy intervals excluded), Disagreements (vs a brute-force reference), derived states, JSON round trip, fingerprint matching |
| `test_batch.py`             | `pcg.batch`         | filename BPM tags (parse priority, strip/format), BPM rename incl. the Annotation sidecar, input collection (WAV preferred), worker count limits, annotated recordings found after renames |
| `test_reanalysis.py`        | `pcg.reanalysis`, `recording`, `annotation`, `cli` | selected audio/context/channel extraction, recording-clock alignment, boundary preservation, empty/invalid results, native pipeline on synthetic PCG, JSON without saving |
| `test_reanalysis_workspace.py` | `app.workspace`, `app.state` | range BPM hint, undo/redo, cancellation/failure, in-flight edits, stale Annotation results, real CLI subprocess protocol |

## Scope (intentional)

No real audio: a few tests write tiny synthetic WAV/FLAC files to `tmp_path`. The
end-to-end engine is validated separately against the Annotations by
`benchmarking/run_benchmark.py` and, without ground truth, by
`benchmarking/state_invariants.py`. Qt interaction checks run offscreen, including
selected-range reanalysis, gain editing and waveform display; most app logic lives
in the tested modules (`annotation`, `analysis`, `context`, `batch`).
