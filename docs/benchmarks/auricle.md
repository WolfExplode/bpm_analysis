# Auricle ECG-referenced exercise benchmark

The production detector at 79e57f2 returned predictions on all 107 sessions from
70 participants. The main exercise deficit is visible even outside measured
tempo changes. The sharpest drop is in the first 15 seconds of exercise.

These are proxy scores against detected ECG R peaks plus **47 ms** (median of
5,793 usable template estimates). Keep them separate from manual acoustic S1 F1.
Neither ECG detection nor a common delay guarantees correct individual S1 timing.

| Condition | Reference beats | F1 ±60 ms | F1 ±100 ms | Misses ±100 ms | Extras ±100 ms |
|---|---:|---:|---:|---:|---:|
| All scored time | 210,371 | 90.98% | 92.66% | 20,237 | 9,906 |
| Rest | 109,628 | 94.30% | 95.46% | 6,393 | 3,420 |
| Exercise | 20,309 | 70.73% | 73.88% | 6,627 | 3,046 |
| Rest immediately before exercise | 2,600 | 91.47% | 92.80% | 240 | 126 |
| Exercise onset | 3,206 | 59.45% | 63.59% | 1,357 | 760 |
| Sustained exercise | 17,103 | 72.83% | 75.80% | 5,270 | 2,286 |
| Early recovery | 3,712 | 94.22% | 94.85% | 274 | 99 |
| All measured tempo changes | 24,093 | 90.90% | 92.94% | 2,195 | 1,132 |
| Rest with tempo change | 12,411 | 93.98% | 95.05% | 827 | 379 |
| Other rest | 97,217 | 94.34% | 95.52% | 5,566 | 3,041 |
| Exercise with tempo change | 610 | 65.47% | 69.42% | 223 | 118 |
| Other exercise | 19,699 | 70.90% | 74.02% | 6,404 | 2,928 |

All 54 participants with at least 20 references in each condition scored lower
during exercise than rest (median change −23.17 percentage points at ±100 ms).
Of 43 eligible for the immediate pre-exercise to onset comparison, 40 scored
lower at onset (median change −30.48 points). Only 10 participants had enough
exercise beats both inside and outside tempo changes. Treat that contrast as
exploratory.

Exercise sensitivity was 67.37% and precision was 81.79%. Just 1,142 of 6,627
misses had a predicted S2 within 100 ms. Review missed beats at onset for audio
quality, candidate loss and phase errors before changing the decoder. The
benchmark cannot isolate motion, changing S1 delay or residual ECG errors.

## Coverage and sensitivity

Of 56.74 hours, 48.84 passed ECG and edge checks. Flat audio exclusions left
45.02 hours across 104 sessions and 69 participants. Of 206 exercise bouts in
103 sessions, the primary analysis retained 3.41 of 4.66 labeled exercise hours
(73.1%) across 90 sessions and 58 participants. Rest coverage was 83.6%.
Scores describe retained time and may favor easier segments.

Including constant audio lowered ±100 ms F1 to 89.02% overall, 93.55% at rest
and 73.20% in exercise. Restricting the primary analysis to blocks with zero
flagged RR intervals gave 93.58%, 96.23% and 75.30% respectively.

## Reproduction

Run from the repository root with [Auricle 1.0.1](https://physionet.org/content/auricle/1.0.1/)
in the sibling research library under Datasets/PCG. Use --root to override the
dataset location. Lower --workers on machines with limited memory.

    python -m benchmarking.adapters.auricle outputs/auricle.jsonl --workers 5
    python -m benchmarking.auricle_summary outputs/auricle.jsonl outputs/auricle.csv

The JSONL contains the two sets of QRS times, quality flags, activity changes and
production predictions. The CSV gives per-session counts and durations by group.
Keep both local. The summary pools counts across sessions before computing F1.
In the CSV, raw includes constant audio, strict requires zero flagged RR intervals,
and both use 100 ms. Groups overlap. The all row includes activities beyond rest
and exercise and time with no activity label. Only ECG-qualified spans can have
a measured tempo change.

## Method

- Run the production detector once per complete 1 kHz digital stethoscope channel.
  Apply the WFDB calibration, remove the median, normalize the peak to 0.9 and
  use a temporary floating-point WAV. ECG, activity labels and quality masks
  never enter the detector. A failed analysis counts as all misses.
- Estimate R peaks with the existing HR-band detector on 30 s ECG blocks with
  one second of context on either side where available. Keep final blocks of
  at least 10 s. Require at least 10 beats, gaps below 2 s including edges,
  and at most 10% of RR intervals deviating over 25% from a local median.
  Require at least 90% one-to-one F1 within 60 ms against a second ECG detector
  using absolute peaks of the 8–30 Hz signal. Both detectors can make the same
  mistake. These exclusions can also remove real irregular beats.
- Use a single dataset-wide R-to-S1 offset. Take the median across accepted
  blocks of peak lags in the first 150 ms of the R-aligned mean PCG envelope
  with individual beats peak-normalized. No detector outputs inform the offset.
  Trim 0.5 s at each edge of contiguous accepted ECG spans. Remove full
  clock-aligned seconds of constant PCG from primary scores.
- Match S1 centers one-to-one across the session before selecting subsets.
  Count hits and misses by reference time and unmatched predictions by their own
  time. Possible flips are misses with a predicted S2 in tolerance.
- Use activity codes 0 and 3 for rest and exercise. Onset spans the first 15 s
  of exercise and sustained exercise covers the remainder. Pre-exercise and
  recovery use up to 15 s of immediately adjacent labeled rest.
- Use the existing transition definition on ECG-derived references. Slide over
  16 consecutive intervals within a continuous valid span. Include the entire
  span when the larger median of the two eight-interval halves is at least
  1.2 times the smaller. Merge overlaps. This is independent of activity labels.
- For paired comparisons, pool sessions per participant per condition and require
  at least 20 scored reference beats in each. Report the median of individual
  changes in F1 percentage points. Pooled F1 weights people with more beats
  more heavily and can differ from paired comparisons.
