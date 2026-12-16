# Learning S2 placement from each decoded S1

> **Local annotation quality.** The annotator checked only S1. S2 timings in
> the local manual recordings are inaccurate. Treat manual S2 scores and
> S1/S2 swap counts as exploratory. Use CirCor for S2 timing comparisons.

**Keep low_cycle as the research candidate.** Adding cycle length and
envelope data reduced CirCor S2 errors versus low at both tolerances.
The regressors also trained on unverified local S2 timings. Production
retains an advantage on manually checked irregular S1 windows.

## S2 misses plus extras

Each pair gives errors at ±60 ms / ±100 ms. Lower is better.

| Model | 54 manual outside training | 862 CirCor |
|---|---:|---:|
| Production | 731 / 473 | 2,345 / 1,809 |
| Previous unified (low) | 1,350 / 532 | 1,708 / 1,282 |
| low_delay | 1,407 / 485 | 1,378 / 1,078 |
| **low_cycle** | **960 / 396** | **1,256 / 1,064** |
| Three-class control (three) | 1,395 / 577 | 1,742 / 1,318 |
| three_delay | 1,400 / 498 | 1,408 / 1,116 |
| three_rank | 1,807 / 833 | 1,778 / 1,316 |

At ±60 ms, low_cycle improved 25 manual files and worsened 14 versus low.
At ±100 ms, 24 improved and two worsened. The paired 95% intervals for
the error changes were −678 to −146 and −219 to −67 respectively.
The corresponding CirCor intervals were −640 to −311 and −284 to −159.
Including all 53 training files brings manual S2 errors to 1,206 / 480
versus production’s 1,211 / 779, with the same annotation limitation.

## S1 and phase checks

| Group | Production | low | low_cycle |
|---|---:|---:|---:|
| Outside manual S1 errors | 300 / 254 | 276 / 226 | 279 / 231 |
| Irregular manual S1 errors | 68 / 66 | 100 / 96 | 100 / 96 |
| Tempo transition S1 errors | 56 / 50 | 66 / 62 | 66 / 62 |
| CirCor S1 errors | 1,610 / 1,266 | 1,438 / 1,068 | 1,439 / 1,065 |
| Outside manual swaps | 123 / 130 | 102 / 109 | 106 / 112 |
| CirCor swaps | 873 / 914 | 744 / 777 | 734 / 765 |

Most of the gain comes from S2 timing. Manual swaps increased slightly
versus low, with both paired intervals spanning zero (−3 to +12 and
−4 to +10). CirCor swaps decreased (−22 to +1 and −25 to −1).

## Design

The [phase study](unified-phase.md) used the same frame-based S2 picker
for every unified classifier. It chose a peak by maximum nearby S2 frame
probability and could fall back to nominal timing. This experiment varies the
S2 placement step while holding the decoded S1 sequence fixed within each
comparison. Production remains unchanged.

- **three_rank** uses the S2 log odds from the existing three-class model.
  It chooses the highest-scoring proposal between consecutive S1s, with no
  extra threshold. Empty intervals retain the existing fallback. Compare
  against **three**, which uses the same S1 scores.
- **low_delay** and **three_delay** predict the time from S1 to S2 directly.
  A separate regression model takes the next 60 S2 probabilities at 10 ms
  spacing and the median at each lag across nine neighboring beats. Compare
  against **low** and **three** respectively.
- **low_cycle** adds the decoded cycle duration and 60 envelope samples
  normalized by their maximum. It uses the same regression architecture.
  This follow-up was motivated by errors on fast manual recordings in the
  first run, so its manual results are exploratory.

Direct estimates can fall between peaks. Rounding to samples and keeping S2
inside the decoded cycle are the only placement constraints. Pass 3 still
handles the incomplete final beat, noise and state boundaries. Moving an S2
can shift a neighboring S1 boundary, so final S1 midpoint scores can change.

Both regressors train on 47,102 cycles from a pool of 53 manual recordings
with out-of-fold frame probabilities and 1,000 CirCor training recordings.
For each pair of consecutive centered S1 proposals labeled positive in the
training set, require both in one labeled window and exactly one S2 between
them. The target is the annotated S2 center minus the first proposal time.
At evaluation, anchors come from the S1 decoder. Each fit uses 200 rounds
of histogram gradient boosting with absolute error loss. Exported tree
predictions were checked against the training implementation.

## Benchmark scope

The live manual list contains 107 recordings and excludes the withdrawn
DJI 02. Compare the 54 outside training separately. CirCor covers 862
evaluation recordings from 288 subjects. Both datasets have explicit S2
annotations. ECG-only sessions cannot establish S2 timing. Manual controls
and CirCor phase counts for production, low and three are checked against
the preceding study recording by recording.

The [aggregate CSV](unified-s2.csv) includes all manual recordings, the
outside subset, irregular and tempo S1 windows, and CirCor. Errors count
misses plus extra predictions, so a misplaced sound can count twice.
For phase rows, flip counts opposite labels among mutual nearest matches.
Elsewhere flip is the older missed-event proxy. Intervals below resample
paired recordings or CirCor subjects 10,000 times with seed 42 and fixed
predictions. They exclude training variability and model selection effects.

## Reproduce

Use the same inputs, cached acoustic features, models and per-recording
controls as the phase study. Generated weights and per-recording results
stay under outputs/unified_s2.

~~~powershell
$env:OMP_NUM_THREADS = "4"
$env:OPENBLAS_NUM_THREADS = "1"
python -X utf8 -m research.unified_s2 train --workers 6
python -X utf8 -m research.unified_s2 evaluate --workers 9
python -X utf8 -m research.unified_s2 report
~~~
