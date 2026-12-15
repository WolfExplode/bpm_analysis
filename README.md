<p align="center">
  <a href="README.md">English</a> |
  <a href="README-JP.md">日本語</a>
</p>

# Heartbeat BPM Analyzer

This tool is a heuristic based algorithm for phonocardiogram (PCG) Analysis.
It analyzes audio recordings of heart sounds to detect heartbeats and graphs the Beats Per Minute (BPM) over time.

## Overview

Full recordings and selected ranges use the same native engine. A failed BPM
plausibility check flags the result for review. It never triggers a retry.
[Reference projects](references/README.md) are kept separately for comparisons.

```
pcg/
  engine/        the algorithm: PCG audio in, beats / states / BPM out (pure computation)
  recording.py   Recording identity (fingerprint of the decoded audio), audio loading, channels
  analysis.py    Analysis files: the saved result of one run, kept in the library folder
  annotation.py  Annotations: hand-verified S1 / S2 / noisy / no heartbeat audio spans (the ground truth)
  batch.py       run queue, BPM filename tags
  cli.py         python -m pcg analyze / inspect / export / rename
  app/           the desktop app: run screen + workspace
```

Terms (Recording, Analysis, Annotation, Defect, Disagreement, ...) are defined in
[CONTEXT.md](CONTEXT.md); the design is in [docs/workspace-requirements.md](docs/workspace-requirements.md).

See the [project guide](docs/README.md) for the repository layout, [evaluation](benchmarking/README.md), [model training](training/README.md), [research reports](research/README.md), and [diagnostic tools](tools/README.md).

- **Analyses** are stored in `library/` (or `$PCG_LIBRARY`), keyed by a fingerprint of the
  recording's audio samples, so renaming a file (including writing BPM into its name) never
  loses its Analysis. Nothing is written next to your recordings except Annotations.
- An Analysis shows a **stale** badge when `pcg/engine/config.py` or the engine code changed since
  it was made. It is only re-run when you ask (Ctrl+R / Run).
- **Annotations** are `<recording>.annotation.json` next to the recording. For recordings inside a
  protected folder (default `inputs/`), Save As starts in the last folder used to save or open labels.
  It falls back to Downloads when that folder is unavailable.

## Configuration
All engine parameters live in `pcg/engine/config.py` — the only place they are tuned; the app has
no parameter editor. Per-run settings (channel, start offset, start-BPM
hint) are chosen on the run screen or the CLI. `tests/test_engine_boundary.py` keeps UI and file
code out of the engine.

## Installation

```bash
pip install -r requirements.txt
```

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
python -m pcg export rec.wav --bpm-csv bpm.csv [--source annotation] --summary summary.txt
python -m pcg rename inputs/                      # write BPM tags from existing Analyses
```

`reanalyze-range` also accepts `--algorithm native`, `--channel mixed|left|right`
and `--context SECONDS` (default 15 per side). It returns the selected S1/S2 spans
as JSON on the recording's clock and writes no Annotation or library files.

The start-BPM hint defaults to the filename tag. For breakpoint debugging,
run `python -m pcg analyze <file>` under a debugger.

## Testing

**Unit tests** — fast, deterministic, no audio fixtures:
```bash
pip install -r requirements-dev.txt
python -m pytest
```
See [tests/README.md](tests/README.md) for the per-module coverage table.

**Benchmark runner** — runs the engine on every annotated recording and compares predicted S1
states against the Annotation, reporting `phase_flip` / `miss` / `extra` per file:
```bash
python benchmarking/run_benchmark.py [input_dir] -j 4   # default: inputs/
```

The native detector refines S1 candidates using a bundled gradient-boosted classifier
trained on 53 recordings with manual state sequences. It compares each peak's
envelope shape and timing with sounds one and two cycles away. A sequence decoder
combines those scores with changes in beat interval to select S1 peaks, and can
restart after a gap. Setting the engine parameter
`enable_s1_classifier` to false selects the previous timing-based phase logic.
The trainer reserves whole recordings within each difficulty level before fitting.
The shipped weights were trained with scikit-learn 1.8.0 and PyTorch 2.11 using the
two commands below.

The classifier also reads a frame model: a small convolutional network that labels
every 10 ms of the band-passed audio as S1, S2 or neither from its 25–295 Hz
spectrum. It adds how each candidate sounds to the envelope and rhythm evidence, and
its S1 and S2 probabilities appear as traces in the workspace. The engine runs it with
NumPy (`pcg/engine/frame_model.npz`); training needs PyTorch, preferably with CUDA:
```bash
python -m training.train_frame_model inputs --steps 4000 --ephnogram <EPHNOGRAM root>
python -m training.train_s1_classifier inputs --frame-oof outputs/frame_model/oof.npz
```
The first command never trains on the classifier's reserved recordings. It splits the
rest into folds by uploader or series, so the out-of-fold probabilities the classifier
is trained on come from a model that never heard that source. Retrain both together:
without the frame model file the frame features are missing and the trees send them
down an untrained default branch.

`--ephnogram` adds half of each training batch from
[EPHNOGRAM](https://physionet.org/content/ephnogram/) exercise and rest recordings. They are
labelled from the simultaneous ECG
([training/ephnogram_frames.py](training/ephnogram_frames.py)), using only windows
whose PCG is noted Good and whose ECG timing is physiological. See
[EPHNOGRAM training](docs/benchmarks/ephnogram-training.md). On a GPU the frame trainer
takes about two minutes, and the classifier trainer about thirty seconds.

The sequence decoder also reads the frame model directly. It adds the model's S1 log
odds, capped at ±1, to each candidate's classifier score (`s1_frame_evidence_weight`,
`s1_frame_evidence_clip`), and adds a candidate where the model finds an S1 that has no
envelope peak (`s1_frame_candidate_threshold`). See
[frame-evidence decoding](docs/benchmarks/frame-evidence-decoding.md). Pass 3's gap state
insert is off by default, because it added more false beats than real ones once the
classifier chose the beats ([Pass 3 ablation](research/reports/pass3-ablation.md)).

With at least five confident examples of each sound, the decoder compares candidate
spectra with the recording's median S1 and S2 spectra. It also estimates the typical
S1-to-S2 delay from complete cycles and checks for S2 near that delay. It skips this
timing check when the 90th percentile of beat intervals exceeds 1.25 times the 10th.
Together these adjustments can change a candidate's score by at most ±1.

A second tree ensemble compares the attack, centre and decay of neighbouring sounds
across three frequency bands, plus the timing of alternating candidates. It contributes
up to 75% of the combined score when the first classifier is uncertain. Pass 3 keeps
the observed timeline when high-frequency noise flags overlap at least a quarter of
eight or more S1s. This guard applies only when the learned classifier ran.

Run `python -m training.train_phase_model` to reproduce `pcg/engine/phase_model.npz`
from CirCor. See the [phase discrimination benchmark](docs/benchmarks/phase-discrimination.md)
for the training split, ablation and remaining failure cases. See the
[35-configuration S1 study](research/reports/s1-ablation.md) for comparisons of
the individual passes, single-model alternatives and the verified implementation cleanup.
The [unified classifier follow-up](research/reports/local-s1.md) evaluates local timing
and acoustic templates on exercise, irregular rhythms and tempo changes.

`benchmarking/run_benchmark.py` reports predicted S1s inside spans marked noisy, or
in time no Annotation span covers, as unscored rather than as errors. An unmatched S1 in a
**No heartbeat audio** span counts as an extra detection. Neither kind of span
contributes an S1-to-S1 interval to the annotation BPM calculation.

**Invariant gate** — `python benchmarking/state_invariants.py` (no ground truth needed; see
[tools/README.md](tools/README.md)).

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
