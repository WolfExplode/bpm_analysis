# S1 phase discrimination and noise repair

This experiment compares the previous native detector (including recording-specific
adaptation) with the supplemental phase classifier and the noise-repair safeguard.
All numbers below are pooled event F1 percentages at ±100 ms unless stated otherwise.
Each reference can match one prediction. A predicted S2 near a missed S1 counts
as a possible phase flip, already included in the misses.

| Source | Scored recordings | Before | Classifier only | Both | Misses before → after | Extras before → after |
|---|---:|---:|---:|---:|---:|---:|
| Manual | 105 | 99.430 | 99.450 | 99.468 | 320 → 334 | 321 → 264 |
| CirCor, unseen subjects | 862 | 94.191 | 96.268 | 96.259 | 930 → 656 | 1045 → 610 |
| PhysioNet 2016 | 2873 | 97.457 | 97.824 | 97.938 | 1607 → 1662 | 2695 → 1807 |
| Group F within PhysioNet | 108 | 82.805 | 84.482 | 86.668 | 576 → 497 | 949 → 657 |
| PASCAL A | 20 | 85.271 | 88.298 | 88.298 | 11 → 10 | 46 → 34 |
| PASCAL B | 85 | 80.672 | 80.949 | 80.949 | 126 → 125 | 127 → 124 |

At ±60 ms CirCor rose from 93.103 to 95.242, PhysioNet from 96.695 to 97.261
and group F from 77.822 to 82.463. The separate VSMDB ECG proxy benchmark
(260 files, 69.5 ms common offset) rose from 86.551 to 89.800 at ±100 ms.

## Why the decisions changed

The new ensemble compares relative spectral energy around a peak with its neighbours,
including the attack and decay. It measures the spread of alternating intervals and
pools acoustic differences across seven same-parity candidates. The original S1
classifier remains in the decoder. Its recording-wide mean absolute score controls
how much to blend in the second classifier. This is a confidence heuristic.
The second model receives at most 75% weight.

For recordings with at least eight S1s, if noise windows intersect at least 25%
of the detected S1 spans, the learned detector keeps the measured sequence instead
of rebuilding the recording's noisy intervals. Noise markings remain available.
The guard can also retain erroneous detections in genuinely noisy recordings.

| Group F example | Before | Classifier only | Both | Observation |
|---|---:|---:|---:|---|
| f0051 | 20.78 | 38.46 | 75.00 | Previously 33 of 38 predicted S1s were synthesized by noise repair. |
| f0045 | 40.00 | 58.14 | 71.60 | Previously 71 scored predictions for 34 references. Extras fell from 50 to 18. |
| f0060 | 54.05 | 66.67 | 65.71 | Noise safeguard slightly reduced the classifier gain. |
| f0071 | 16.39 | 24.81 | 24.81 | Frame model strongly preferred the opposite phase. 38 of 42 remaining misses have nearby predicted S2s. |

Possible flips fell from 635 to 410 on CirCor and 214 to 181 on group F.
PASCAL B still had 113. PhysioNet group C fell from 95.251 to 94.854.
On manual data, 0336-Vian-Bike-Exercise worsened from 30 to 57 errors,
while 0830-Fast-Heart-Bike improved from 91 to 45.

## Reproduction and limitations

Run from the repository root with the PCG library in the adjacent research repository.

    python -m benchmarking.train_phase_model --output outputs/phase_check.npz
    python -m benchmarking.adapters.pcg_library --phase > outputs/phase_comparison.jsonl

The trainer uses the first 1,000 sorted CirCor recordings after a seed-0 shuffle.
It excludes every training subject from evaluation. Of 863 remaining recordings one
has no labels. The exported model matched the packaged weights byte for byte.
The comparison command disables both new steps for the off arm and keeps
recording adaptation enabled. See [library conventions](../../benchmarking/pcg_library_results.md)
for annotation exclusions. Use only the on arm of the VSMDB adapter for current results.

The manual benchmark uses all 56,213 reference S1s with grouped flip suppression
disabled. It includes recordings used to fit earlier components. The manual set
has grown since the previous 70-file evaluation. The public benchmarks informed
model selection and error analysis, so these are development results even where
subjects were excluded from model fitting.
