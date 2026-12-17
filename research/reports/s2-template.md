# Recording-specific S2 template

Re-picking each cycle's S2 by similarity to the recording's own S2 envelope
shape reduced S2 errors on CirCor and PhysioNet 2016 without changing S1.
Filling S2-less cycles from the template did not help. The step is off by
default (`s2_template_refine`).

## Results

Errors are misses plus extras for S2 centers inside labeled windows.

| Dataset | Arm | ±60 ms errors | ±100 ms errors | ±100 ms F1 |
|---|---|---:|---:|---:|
| CirCor, 862 held-out recordings | Baseline | 2,332 | 1,798 | 94.63% |
| | Template | 2,231 | 1,703 | 94.91% |
| | Template + fill | 2,330 | 1,766 | 94.73% |
| PhysioNet 2016, 2,873 recordings | Baseline | 11,004 | 7,338 | 95.61% |
| | Template | 10,805 | 7,107 | 95.75% |
| | Template + fill | 10,921 | 7,485 | 95.52% |

Template versus baseline, paired 95% bootstrap intervals for the error change
(5,000 resamples, NumPy `default_rng(42)`):

| Dataset | Unit | ±60 ms | ±100 ms |
|---|---|---:|---:|
| CirCor | 288 subjects | −101 (−142 to −61) | −95 (−134 to −56) |
| PhysioNet 2016 | 2,873 recordings | −199 (−275 to −126) | −231 (−306 to −159) |

CirCor: 61 recordings improved and 14 worsened at ±100 ms. PhysioNet: 143
improved and 51 worsened. S1 errors changed by at most 5 per dataset. PhysioNet
recordings can share subjects, so its interval is optimistic.

The structural gate (`benchmarking/state_invariants.py inputs`, 917 WAVs)
passed with the template on: no defect total increased; swap mismatches fell
from 162 to 161.

## Method

`refine_s2_by_template` runs after the learned S1 decoder in
`apply_s1_classifier`. The template is the median zero-mean, unit-norm
envelope window (±90 ms) around the recording's current S2s; at least six are
required. For each cycle it scores candidate peaks 65–450 ms after the S1. A
candidate replaces the current S2 when its correlation with the template is at
least 0.65 and exceeds the current S2's by 0.25. These thresholds come from the
[Kalman prototype](kalman-events.md) and were not tuned on this data.

The idea is the adaptive waveform template of
[Huo et al. 2026](https://doi.org/10.1088/2057-1976/aea57f), applied as a
consistency check on S2 choice rather than as a tracker. The learned S1 path
already compares candidates with recording-specific spectral templates
(`recording_evidence`).

## Limits

Local manual S2 timings are unverified (see [unified S2](unified-s2.md)), so
this uses public datasets only. The gain is smaller than the learned
`low_cycle` placement in that study (CirCor ±100 ms errors 1,064 against
production 1,809 there); the two are not yet compared on one protocol.

## Reproduction

Run `python -m research.s2_template` from the repository root; `--limit 10`
uses every tenth recording. Per-recording counts go to `outputs/s2_template/`.
