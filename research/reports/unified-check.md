# Can one classifier replace the production S1 decisions?

> **Local annotation quality.** The annotator checked only S1. S2 timings in
> the local manual recordings are inaccurate. Treat manual S2 scores and
> S1/S2 swap counts as exploratory. Use CirCor for S2 timing comparisons.

This historical comparison includes a subsequently withdrawn annotation for
DJI 02. Use the [updated phase benchmark](unified-phase.md) for results on
the 107 active manual recordings.

**Keep production for the annotation workspace.** The best unified detector
reduced public S1 errors by 701 and improved exercise recall. On the 55
manual recordings outside classifier training it added 272 S1 errors and
585 S2 errors. The 44-input model lost too much accuracy to justify its
smaller feature set.

## Comparison

Micro F1 in percent at ±100 ms. [Full paired counts](unified-check.csv)
include ±60 ms, misses, extras, possible phase swaps and the number of
recordings with fewer or more errors. An error is a miss or an extra.

| Group | Production | Unified + timing | Unified alone | Compact |
|---|---:|---:|---:|---:|
| Manual S1, 108 recordings | 99.686 | 99.557 | 99.154 | 99.232 |
| Outside training S1, 55 | 99.639 | 99.296 | 98.599 | 98.773 |
| Outside training S2, 55 | 99.330 | 98.591 | 97.846 | 97.956 |
| Irregular intervals outside training | 98.979 | 95.128 | 91.504 | 94.134 |
| Tempo changes outside training | 99.199 | 97.417 | 97.543 | 97.529 |
| Public acoustic references, 3,840 | 97.532 | 97.876 | 97.690 | 97.285 |
| Auricle ECG proxy, 107 sessions | 92.656 | 94.319 | 93.917 | 93.144 |
| Auricle exercise | 73.883 | 81.377 | 78.549 | 77.840 |

The same directions hold for production versus unified + timing at ±60 ms.
Outside-training S1 F1 fell from 99.566 to 99.124, public S1 F1 rose
from 96.799 to 97.129 and exercise F1 rose from 70.740 to 77.383.

### What drives the result?

- On 2026-07-13 09-32-57 DJI 02.wav, production missed 17 S1s and added
  15. Unified + timing missed 161 and added 171. Of those 161 misses,
  119 had a predicted S2 within 100 ms, a possible phase swap. Replaying
  the cached unified predictions without noise repair raised errors from
  332 to 418. Problems were already present before repair.
- All recordings remain in the table. As a sensitivity check, the other
  54 outside-training files went from 254 to 226 S1 errors, but S2 errors
  increased from 473 to 532. Irregular-window S1 errors rose from 66 to 96
  and tempo-window errors from 50 to 62 on those files. The windows overlap.
- Across all 55 outside-training files, unified + timing improved S1 error
  counts on eight and worsened eleven. The paired recording bootstrap 95%
  interval for the F1 change spans −0.97 to +0.11 percentage points.
- Exercise misses fell from 6,627 to 4,102 and extras rose from 3,046 to
  3,316. The paired participant bootstrap interval for the F1 change is
  +5.93 to +9.06 points. Without timing support, extras fell to 2,262 but
  misses climbed to 5,711. The choice depends on how much missed beats
  and false detections matter for the use case.

Intervals use 10,000 resamples of fixed predictions with seed 42. They
omit retraining and model selection uncertainty. These development sets
have been used to compare prior models. They are not fresh test sets.

## What was simplified

All three alternatives use the existing frame network and envelope
proposals. They bypass heuristic Pass 1 and Pass 2 classification, the
separate phase ensemble and the direct frame log-odds adjustment. A single
tree ensemble scores S1 candidates. Each alternative keeps the same
[short-cycle decoder and S2 placement](short-cycles.md), including candidate
centering, plus Pass 3. The comparison measures detection, not BPM curves,
recovery estimates, runtime or a complete replacement for the workspace.

- **Unified + timing** (low) uses the existing [0.01 model](noise-weights.md)
  with 182 inputs, including spectral, rhythm and recording-level features.
  Two projected-neighbor timing terms adjust the scores before decoding.
- **Unified alone** (single) uses the exact same trees without those terms.
  The decoder still constrains successive intervals.
- **Compact** retrains on 44 inputs with the same training rows, exercise
  weight and tree settings. It uses relative level, six neighboring intervals
  with amplitude ratios and local medians, six envelope offsets, seven frame
  features and 12 acoustic context values. It omits both timing terms.
  On manual and public inputs the benchmark verifies the standalone compact
  extractor against the training columns for every candidate.

Production ran from audio with benchmark filename hints on all 108 manual
recordings. Alternatives reused the identical envelope, raw candidates,
frame outputs and noise intervals. Manual labels were read live. Training
used 53 manual files with out-of-fold frame scores and 1,000 CirCor files,
plus downweighted exercise examples. The public comparison replays the
current decoder and Pass 3 on cached inputs and production seeds from 862
CirCor, 2,873 PhysioNet 2016 and 105 PASCAL files. Group F is part of
PhysioNet. Auricle used [saved production predictions](auricle-comparison.md)
and five participant-separated folds for the alternatives. The ECG proxy
uses a fixed 47 ms lag. It does not provide acoustic S2 ground truth.

## Reproduction

Prepare the [noise-weight study](noise-weights.md) caches and low weights
first. Run from the repository root. Compact weights and per-recording
results stay under outputs/unified_check. The report command writes the
summary CSV in research/reports. No bundled weights are modified.

~~~powershell
$env:OMP_NUM_THREADS = "3"
$env:OPENBLAS_NUM_THREADS = "1"
python -X utf8 -m research.unified_check train --workers 3
python -X utf8 -m research.unified_check manual --workers 7
python -X utf8 -m research.unified_check public --workers 7
python -X utf8 -m research.unified_check auricle --workers 5
python -X utf8 -m research.unified_check report
~~~
