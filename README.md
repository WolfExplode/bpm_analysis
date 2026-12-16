<p align="center">
  <a href="README.md">English</a> |
  <a href="README-JP.md">日本語</a>
</p>

# Heartbeat BPM Analyzer

Analyze heart sound recordings (PCGs), review S1 and S2 labels, and export
heart rate over time. The native engine combines rhythm and timing rules with
three trained models. The package includes the model weights. See [how the detector works](docs/native-engine.md).

## Overview

Full recordings and selected ranges use the same native engine. A failed BPM
plausibility check flags the result for review. It never triggers a retry.
[Reference projects](references/README.md) are kept separately for comparisons.

```
pcg/
  engine/        the algorithm: PCG audio in, beats / states / BPM out (pure computation)
  recording.py   Recording identity (fingerprint of the decoded audio), audio loading, channels
  analysis.py    Analysis files: the saved result of one run, kept in the library folder
  annotation.py  Annotations: S1 / S2 / noisy / no heartbeat audio spans
  batch.py       run queue, BPM filename tags
  cli.py         python -m pcg analyze / inspect / export / rename
  app/           the desktop app: run screen + workspace
```

Terms (Recording, Analysis, Annotation, Defect, Disagreement, ...) are defined in
[CONTEXT.md](CONTEXT.md); the design is in [docs/workspace-requirements.md](docs/workspace-requirements.md).

See the [project guide](docs/README.md) for the repository layout, [evaluation](benchmarking/README.md), [model training](training/README.md), [research reports](research/README.md), and [diagnostic tools](tools/README.md).

- **Analyses** are keyed by decoded audio samples, so renaming a recording preserves its link.
  Source checkouts use `library/` in the repository. Wheel installations use
  `~/.pcg/library/`. Set `PCG_LIBRARY` or pass `--library PATH` before the command to override it.
- The **stale** badge indicates changed parameter values or engine code.
  Reanalysis runs on request (Ctrl+R or Run).
- **Annotations** are `<recording>.annotation.json` next to the recording. For recordings inside a
  protected folder (default `inputs/`), Save As starts in the last folder used to save or open labels.
  It falls back to Downloads when that folder is unavailable.

> **Local annotation quality.** The annotator checked only S1. S2 timings in
> the local manual recordings are inaccurate. Treat manual S2 scores and
> S1/S2 swap counts as exploratory. Use CirCor for S2 timing comparisons.

## Configuration
[Engine defaults](pcg/engine/config.py) are grouped by purpose.

| Group | What it controls |
| --- | --- |
| `MODEL_PARAMS` | S1 refinement and the weight of frame model evidence |
| `ALGORITHM_PARAMS` | Preprocessing, peak detection, pairing, state correction, BPM and HRV |
| `DIAGNOSTIC_PARAMS` | Gap overlays and BPM plausibility warnings |

The engine and saved analyses use one flat `DEFAULT_PARAMS` dictionary.
Choose the channel, start offset and initial BPM hint per run in the app or CLI.
See [dataset locations](benchmarking/README.md#dataset-locations) for research data.

## Installation

Use Python 3.11 or newer. From the repository root in a virtual environment, run

```bash
python -m pip install -e .
```

Use `python -m pip install .` for a standalone installation. Both provide
`pcg` for CLI commands and `pcg-workspace` for opening the workspace.
The existing `python -m pcg` commands work from a checkout too.

[pyproject.toml](pyproject.toml) defines dependencies and optional extras.
Use `.[dev]` for tests, `.[training]` for model fitting, or `.[springer]`
for reference comparisons. Run research, training and comparison scripts
from the checkout. The wheel includes the application and engine only.

FFmpeg on your PATH is only needed for formats libsndfile can't decode (e.g. m4a / video files).

## How to Run

```bash
python -m pcg                      # the app (run screen + workspace)
python -m pcg app path/to/rec.wav  # open one recording in the workspace
```

**Run screen:** drop recordings or folders, pick the channel / parallel
jobs, optionally set a start BPM or skip per row, then Run. Double-click a row to open it.
"Write BPM into filenames" renames the selected recordings with their `[start,min-maxbpm]` tag.

**Workspace:** stacked lanes on one time axis — states (Analysis vs Annotation, with
Disagreements and Defects), signal (envelopes, peaks; hover a peak for its labels, scores and
reasoning), heart rate, and optional lanes for every debug trace the engine emits (toggle them in
the Traces panel; choices persist). Keys (also under Help → Keys):

The sliders button adds playback gain points to the Signal graph. Beside it, the descending-curve
button adds **recovery starts** to the Heart rate graph. Click the button, then the graph; drag a
diamond to reposition it, or select it and press Delete/Backspace. Right-click retains the BPM readout.
Click the button again or press Escape to cancel placement. Recovery starts are remembered per
recording in the app settings.

Recovery lines run from each start to 1, 2, 3, 5, 10, 15, 20 and 30 minutes, where data permits.
Hover an endpoint for its signed slope in bpm/s and BPM change. Each endpoint uses the time-weighted
average over ±2 seconds; the start uses the curve value at the marker. Measurements follow the
visible smoothed Annotation BPM when available, otherwise Result BPM. Lines stop before missing
data (including gaps over 5 seconds), the next recovery start, or a rise of at least 5 BPM above
the running recovery low that persists for 10 seconds. This cutoff scans the intervening curve,
so a later endpoint cannot bridge renewed exertion just because BPM has fallen again.

| Key | Action |
|---|---|
| Space / T | play-pause / toggle original vs filtered audio |
| Click · Shift+drag · Shift+click | move playhead · loop region · clear it |
| Left-drag on a plot / Middle-drag | scrub the playhead / pan the timeline |
| 1 / 2 | place S1 / S2 at the playhead |
| X or Del / F | delete / relabel S1↔S2 |
| N + drag | Noisy (gray) — a heartbeat may be present but noise obscures it |
| M + drag | No heartbeat audio (purple) — e.g. the stethoscope lifted or audio cut out |
| Drag either span’s edge in States | resize the span |
| A | replace the loop region with the algorithm's output |
| ] / [ | next / previous Defect or Disagreement |
| Ctrl+Z / Ctrl+Shift+Z / Ctrl+S | undo / redo / save Annotation |
| Ctrl+R | re-run the engine in a fresh process (picks up code edits) |
| Ctrl+Shift+R | re-detect and re-label the selected range |
| Ctrl+Shift+C | copy the visible window as text for an LLM |

To re-label just part of a recording, **Shift+drag** a range and click **Re-label
selection…** (Ctrl+Shift+R). Optionally supply a BPM
hint, then run. The engine processes original audio with up to 15 seconds of
context on each side. Only Annotation labels inside the selection are replaced;
sounds crossing its edges are clipped, preserving their portions outside it.
The edit is one undo step (Ctrl+Z) and is saved only with Ctrl+S. The full Analysis
remains available for comparison. Failed/cancelled runs and selections with no
detected sounds keep the existing labels. If you edit the selection while a run
is in progress, its result is discarded so your edits are preserved.

## Command Line

```bash
python -m pcg analyze inputs/ -j 8 --rename      # analyze, store in the library, tag filenames
python -m pcg analyze rec.wav --start 5
python -m pcg reanalyze-range rec.wav --from 120 --to 126 --bpm 90
python -m pcg inspect rec.wav --from 120 --to 126 # the same text as Ctrl+Shift+C
python -m pcg export rec.wav --bpm-csv bpm.csv --summary summary.txt
python -m pcg rename inputs/                      # write BPM tags from existing Analyses
```

`reanalyze-range` also accepts `--channel mixed|left|right`
and `--context SECONDS` (default 15 per side). It returns the selected S1/S2 spans
as JSON on the recording's clock and writes no Annotation or library files.

For a BPM curve from verified labels, add `--source annotation` to the export command.

The start-BPM hint defaults to the filename tag. For breakpoint debugging,
run `python -m pcg analyze <file>` under a debugger.

## Testing

The tests use generated audio and offscreen Qt widgets.
```bash
python -m pip install -e ".[dev]"
python -m pytest
```
See [tests/README.md](tests/README.md) for the per-module coverage table.

**Benchmark runner** — runs the engine on every annotated recording and compares predicted S1
states against the Annotation, reporting `phase_flip` / `miss` / `extra` per file:
```bash
python benchmarking/run_benchmark.py inputs/ -j 4
```

`benchmarking/run_benchmark.py` reports predicted S1s inside spans marked noisy, or
in time no Annotation span covers, as unscored rather than as errors. An unmatched S1 in a
**No heartbeat audio** span counts as an extra detection. Neither kind of span
contributes an S1-to-S1 interval to the annotation BPM calculation.

**Invariant gate** — [Compare structural defects on the same recordings](benchmarking/README.md#checking-structural-regressions)
without manual annotations.

## Blender CSV workflow

The historical Blender project can import BPM CSV files exported from the workspace. [Blender project and scripts](https://github.com/WolfExplode/bpm_analysis/tree/7ee71df6c113560c272258663925d8e1670ad679/Blender%20BPM%20tool)

<img src="https://github.com/user-attachments/assets/20130a36-d990-43ba-9cb2-c4d4d248d069" alt="Import BlenderAsj3vbrst4v" width="360" />

Select the Geometry Nodes object and enter edit mode. This will allow you to calculate:
- Heart Rate Recovery (HRR)
- maximal rate of heart rate increase

<img src="https://github.com/user-attachments/assets/f41d8e27-f525-4736-b67a-18de4e4b98e5" alt="Place BlenderAsj3zdst4v" width="360" />
<img src="https://github.com/user-attachments/assets/5d033948-f5b8-485f-9ebe-e9b87a6ee94c" alt="Adjust BlenderAsj3zny4v" width="360" />

You can also make any BPM/Time graph and export it out of blender using the `Import_Export graph data.py` script

Import any CSV file with format: Time(Seconds), Beats Per Minute — e.g. File → Export → BPM CSV in the
workspace, or `python -m pcg export rec.wav --bpm-csv bpm.csv`.
