# Diagnostics and utilities

Run commands from the repository root.

| Tool | Purpose |
| --- | --- |
| [inspect_region.py](inspect_region.py) | Inspect a time window and trace defects |
| [compare_to_annotation.py](compare_to_annotation.py) | Compare predicted sounds with saved labels |
| [migrate_manual_csvs.py](migrate_manual_csvs.py) | Preview legacy CSV conversion. Use `--write` to save annotations. |
| [hr_reactivity.py](hr_reactivity.py) | Analyze smartwatch data with Plotly and ttkbootstrap |
| [DOpus_bpm_analysis.js](DOpus_bpm_analysis.js) | Directory Opus integration using the installed `pcg-workspace.exe`. Set `PCG_WORKSPACE` to its full path if it is outside PATH. |

## Defect scans

The four state-timeline checks are **pure detectors** that now live in the engine
(`pcg/engine/defects/`) — every Analysis runs them and stores the results as
**Defects**, which the workspace lists and jumps between. The scanners here run
them across many recordings:

| concern | detector (`pcg/engine/defects/`) | scanner |
|---|---|---|
| spans overlap each other | `overlaps.py` | `scan_overlaps.py` |
| labels vs boundary list disagree | `coverage.py` | (use `coverage` ad hoc) |
| boundary sequence breaks the cycle | `sequence.py` | `scan_sequence.py` |
| state band disagrees with peak label | `peak_state.py` | `scan_peak_state.py` |

Single-file **audit** tools (one WAV in, explanatory dump out — no detector):

| tool | answers |
|---|---|
| `inspect_region.py` | what peaks/states/noise-windows sit in a time window (or each violation) |
| `compare_to_annotation.py` | how well Pass-3 output matches the recording's Annotation (per-sample agreement, per-state recall, beat count) |
| `gap_decision_audit.py` | why each wide diastole became QUIET vs a phantom-insert GAP |
| `phantom_insert_detector.py` | which rebuilt cycles sit over a flat envelope with no real beat |

## Shared plumbing — `_common.py`

Every scanner/audit tool runs the engine (`pcg.engine.run_analysis`) and feeds
the result to a detector. That boilerplate — `params()`, the `run_pipeline()`
wrapper, `env_sample_rate()`, `bpm_hint_from_name()`, `collect_wavs()`,
`reconfigure_stdio()`, and the CPU-bound `parallel_scan()` process pool — lives in
[`_common.py`](./_common.py), imported by all of them. The detectors deliberately do
**not** import it, so they stay engine-run-free and unit-testable.

For a single recording, the workspace (`python -m pcg`) shows the same information
interactively, and `python -m pcg inspect <rec> --from S --to S` dumps it as text.

`inspect_region.py` is a cross-strip correlator: for a recording and a time window
(or each sequence violation) it prints, time-ordered, every **peak** (with its
`peak_type`), every **cardiac-state** segment (with anchor metadata), and which
**noise/quiet/gap** windows cover the region — the same data the workspace's states
and signal lanes draw. Use it to explain *why* a violation happens.

```
python tools/inspect_region.py "inputs/.../file.wav"            # each violation
python tools/inspect_region.py "inputs/.../file.wav" --at 5.65  # a window
python tools/inspect_region.py "inputs/.../file.wav" --from 5.0 --to 6.2
```

## Invariant gate

A change can improve S1 accuracy while introducing inconsistent state
boundaries or labels. The gate checks these defects independently.

[`benchmarking/state_invariants.py`](../benchmarking/state_invariants.py) runs the
pipeline once per file and applies **all four** detectors, aggregates the totals,
and fails if any defect total or the pipeline error count exceeds the selected
baseline. Exit code 2 means no WAVs, no successful analyses, or a different file
count. A run with no successful analyses cannot replace the baseline. The gate
needs no ground truth (unlike `run_benchmark.py`, which scores against Annotations). Run it before/after any
change to Pass 3 using the [paired run instructions](../benchmarking/README.md#checking-structural-regressions).

Metrics: `overlaps_gap_rebuild`, `overlaps_edge_paint`, `coverage_desync_runs`,
`seq_missing_s1`, `seq_bad_transition`, `swap_mismatches`. The historical baseline lives at
`benchmarking/state_invariants_baseline.json`.

## Missing S1 state (state-sequence violation)

A correct timeline walks one fixed cycle:

```
S1 -> systole -> S2 -> diastole -> S1 -> ...
```

Each state has exactly one legal successor. When the boundary list breaks the
cycle the most visible case is **`diastole -> S2`**: an S2 band sits where an S1
cycle belongs, so the strip appears to be **missing the S1 state** at a beat — even
though the dense `pass3_state_labels` and the boundary list agree with each other
(so neither the overlap nor the coverage check sees it). Use the peak/state check to distinguish
a swapped label from a missing span.

### Files

- `pcg/engine/defects/sequence.py` — pure. `find_sequence_violations(boundaries, sample_rate=...)`
  collapses the boundary list to real-state runs and flags every illegal transition
  between **abutting** runs (a gap / `unknown` between runs legitimately breaks the
  cycle and is not flagged). `summarize()` rolls up by kind / transition.
- `scan_sequence.py` — runs the pipeline (parsing the starting BPM from each file
  name, as the run screen and CLI do by default) and reports violations.
  Exit code `1` if any.

### Usage (from repo root)

```
python tools/scan_sequence.py                       # scan inputs/**/*.wav
python tools/scan_sequence.py "inputs/Difficulty 3" # one subtree
python tools/scan_sequence.py inputs --json tools/sequence_report.json
```

Both `scan_sequence.py` and `scan_overlaps.py` run the pipeline across files in a
**process pool** (the engine is CPU-bound, so processes — not threads —
give real speedup). Defaults to `CPU count - 1` workers; override with
`--jobs N` (`-j N`), or `--jobs 1` for serial debugging.

### Historical example

An earlier run on `#49 ...RSA...` showed `diastole -> S2` at 5.65 s.
Peak 3409 was labelled S1 (Paired) under an S2 band. The 30 mismatches
included alternating swaps from 16 to 22 s. Check the local labels with
`inspect_region.py` before concluding that a beat is missing.

## Overlapping cardiac states

The Pass 3 state timeline (`analysis_data["pass3_state_boundaries"]`) is supposed
to be a **dense, non-overlapping** partition of time into S1 / systole / S2 /
diastole spans. Overlaps (two cardiac meanings claiming the same samples) were
fixed on 2026-10-01 — 1,317 across 108 files, now 0. Causes: the HF-noise clear
found beats through stale `s1` meta keys and cleared to the next S1 *peak*, so the
rebuild painted a second beat over kept segments; S2s were clipped at the next S1
peak rather than its start. Pass 3 now keeps the list sequential
(`_pass3_make_sequential`), and the detector stays as the guard.

### Files

- `pcg/engine/defects/overlaps.py` — pure detector. `find_overlapping_states(boundaries, sample_rate=...)`
  returns one record per overlapping span pair; `summarize(records)` rolls them up.
  No pipeline import, so it is unit-testable and reusable.
- `scan_overlaps.py` — runs the engine on input WAVs and reports overlaps.

### Usage (from repo root)

```
python tools/scan_overlaps.py                       # scan inputs/**/*.wav
python tools/scan_overlaps.py "inputs/Difficulty 5" # one subtree
python tools/scan_overlaps.py path/to/one.wav       # single file
python tools/scan_overlaps.py inputs --json tools/overlap_report.json
```

Exit code is `1` when any file has overlaps, else `0` (handy in CI / a guard test).

### How an overlap is classified

Each record has `kind`:

- **`gap_rebuild`** means at least one span came from `noise_repair` or
  the retired `gap_insert` path. The detector recognizes both for older results.
- **`edge_paint`** covers all other overlaps.

Pass 3 makes boundaries sequential before noise repair. See the
[Pass 3 comparison](../research/reports/pass3-ablation.md) for the removal
of synthetic gap insertion.

## App screenshots — `screenshot_app.py`

Renders the app offscreen and saves `run.png` and `workspace.png`, for reviewing UI changes
without opening a window. Uses its own QSettings scope, so your saved lanes, traces and
y-ranges are untouched.

```
python tools/screenshot_app.py RECORDING OUT_DIR [--from 30 --to 150]
    [--stages "Pass 2,Pass 3"] [--side issues|summary] [--lanes intervals,hrv]
```
