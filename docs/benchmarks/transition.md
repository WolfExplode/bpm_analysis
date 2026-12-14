# Single S1 classifier with directional timing

**Keep the current detector as default.** Replacing Pass 1, the greedy pairing
engine and the candidate and phase scoring ensembles is feasible on aggregate
manual F1. The benefit outside training is too small to justify the losses
during tempo changes and on irregular recordings.

## Paired results

The [full CSV](transition.csv) reports all six variants at ±100 and ±60 ms.
The comparison below uses the centered variant, chosen for performance at
both tolerances outside training. Errors are misses plus extras. F1 is
micro-averaged within each row. Subgroups overlap.

| ±100 ms | Files | Current F1 | Centered F1 | Error change |
|---|---:|---:|---:|---:|
| All recordings | 3,945 | 98.302% | 98.516% | −671 |
| Manual | 105 | 99.701% | 99.758% | −64 |
| Manual excluding 0336 | 104 | 99.795% | 99.771% | +26 |
| Outside training | 52 | 99.632% | 99.634% | −1 |
| Exercise outside training | 8 | 99.680% | 99.770% | −16 |
| Irregular outside training | 26 | 99.507% | 99.444% | +20 |
| Transition recordings outside training | 33 | 99.538% | 99.501% | +14 |
| Only tempo changes outside training | 33 | 99.086% | 98.940% | +8 |
| Group F | 108 | 86.668% | 88.046% | −98 |

On the 52 manual development recordings, misses fell from 126 to 109 while
extras rose from 81 to 97. Seven files improved and nine worsened. At ±60 ms
F1 rose from 99.582% to 99.587% (three fewer errors). The 52 recordings were
used repeatedly to select variants. This tiny margin cannot establish
equivalence on new recordings.

The training recording 0336-Vian-Bike-Exercise went from 113 to 23 errors.
Outside training, 0830-Fast-Heart-Bike-Workout improved from 45 to 28 and
Fast heartbeat while having fun regressed from 16 to 34. All files and
annotations were retained in the primary scores.

Within a continuous labeled window, compare consecutive blocks of eight
reference intervals. Where the larger median is at least 1.2 times the
smaller, include the span from the first to last beat of those 16 intervals.
Merge overlapping spans. Match on the entire file before restricting hits
and misses by reference time and extras by predicted time. Across all 58
transition recordings, the 4,524 S1s within these spans had 56 → 66 errors.
Outside training it was 50 → 58 errors on 2,740 S1s. These windows are
for evaluation only.

## What the experiment removes

The [detector](../../benchmarking/transition.py) retains the frame CNN, envelope
and frame proposals, sequence decoder, frame-based S2 placement and Pass 3.
It replaces the [previous experiment's](frame-prior.md) three candidate scoring
ensembles with one set of 350 trees. Sound, phase and recording features are
computed once with empty heuristic seeds. The model uses live corrected labels
for the same 53 manual training files with out-of-fold frame probabilities
and the original 1,000 CirCor training files. The frame network was frozen.

| Variant | Difference from single | Extra errors outside training at ±100 ms |
|---|---|---:|
| single | Candidate model alone | +26 |
| symmetric | Add projected S1 minus S2 support using a shared interval | +3 |
| directional | Estimate the previous and next intervals separately | +5 |
| combined | Add symmetric S1 support to directional contrast | −3 |
| centered | Also center nearby frame and envelope proposals | −1 |
| positive | Center and use only twice the directional S1 support | 0 |

Directional timing samples the eight-second autocorrelation estimate 1.5 s
before and after each candidate. It interpolates between valid estimates,
which can bridge unreliable regions, and contributes zero when none exist.
Each projection uses the strongest frame evidence within 40 ms. Centering
moves a decoded frame proposal halfway to the nearest envelope peak if
separated by less than 90 ms. This removed 16 errors at ±60 ms outside
training compared with combined but added two at ±100 ms.

Exploratory manual screens also tried shorter feature sets, explicit timing
residuals on either side, mixed in-sample and out-of-fold predictions, weaker
candidate thresholds, reduced decoder penalties and alternative S2 placement.
No main variant matched the current detector inside tempo changes. S2,
recovery and Pass 1 diagnostic outputs were not validated. Experimental
weights remain in the study cache.

## Reproduction

Use the [study cache](s1-ablation.md), the original out-of-fold archive and
the corrected manual files. The fitted model SHA-256 was
5ac5bd53693232d772a124fb00d93c02c1bbdedd51575052fc72286c032bda8b.
The baseline matched the prior audio run on all 3,945 files. Reprocessing
all 105 manual recordings from audio reproduced every count at both
tolerances for baseline, centered and positive.

    python -X utf8 -c "from benchmarking.transition import train; train()"
    python -X utf8 -m benchmarking.transition outputs/tr_all.jsonl
    python -X utf8 -m benchmarking.transition outputs/tr_regions.jsonl --transitions
    python -X utf8 -m benchmarking.transition outputs/tr_audio.jsonl --audio --groups manual --variants centered positive
    python -X utf8 -c "from benchmarking.transition import summarize; summarize('outputs/tr_all.jsonl','outputs/tr_regions.jsonl','docs/benchmarks/transition.csv')"
