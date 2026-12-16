# Can one classifier replace the S1 scoring heuristics?

This comparison used earlier manual annotations. See the [short-cycle
follow-up](short-cycles.md) for a later classifier and revised references.

**Keep the current detector.** Local timing and spectral templates reduced the
previous unified model's manual error surplus from 138 to 5. Retaining the old S2
pairs saved another 16 errors. But the apparent win came from the 53 files used in
training. The other 52 had 35 more errors, with 9 files
improved and 17 worse. No experimental weights were installed.

## Paired results

S1 micro-F1 at ±100 ms. The [full benchmark](local-s1.csv) includes ±60 ms and
misses and extras for all 3,945 recordings. [Manual subgroup results](local-s1-screen.csv)
include the additional tempo-weighted experiments.

| Detector | Manual, 105 | Outside training, 52 | Group F | Pooled |
|---|---:|---:|---:|---:|
| Existing | 99.468 | 99.066 | 86.668 | 98.220 |
| Previous unified with context | 99.345 | 98.964 | 87.823 | 98.299 |
| Local features, out-of-fold manual frames only (pure) | 99.345 | 98.971 | 87.578 | 98.259 |
| Local features, both manual frame sources (adapt) | 99.463 | 98.975 | 86.085 | 98.207 |
| Same with existing S2 pairing (adapt_pair) | 99.478 | 99.003 | 86.147 | 98.214 |

On all manual files, adapt_pair reduced misses from 334 to 320 and increased
extras from 264 to 267. At ±60 ms it saved three errors overall. At ±100 ms the
53 training files saved 46 errors, while the remaining files had 17 more misses
and 18 more extras. Group F had 33 fewer misses but 96 more extras.
The pure model reduced pooled errors by 126 while adding 138 manual errors.

| Manual files outside training | Files | Existing F1 | adapt_pair F1 | Extra errors |
|---|---:|---:|---:|---:|
| Exercise | 8 | 99.680 | 99.658 | 4 |
| Irregular intervals | 27 | 98.590 | 98.442 | 50 |
| Tempo transitions | 33 | 98.707 | 98.582 | 48 |

These overlapping groups score whole recordings. Exercise uses filename keywords.
Within a continuous labeled window of at least 16 intervals, irregularity requires
three or more adjacent interval ratios above 1.25 in either direction. A transition
requires a ratio of at least 1.2 between consecutive eight-interval medians.
These are descriptive filters. The 52 files were used to compare variants and may
include similar recordings to the training material. They are a development check.

Across the 18 exercise files, adapt_pair saved 33 errors. The 0336 bike recording
alone saved 36 (57 → 21) and was in training. Outside training, 0830 improved
45 → 41, 0803 worsened 8 → 12 and the caffeine recording worsened 16 → 38.
In the July 15, 2023 recording, the frame model strongly favors S2 at reference
S1s around 200–281 seconds. The reference interval drops from about 0.53 to 0.26
seconds at entry. This merits manual phase review. All reference labels and scores
were retained.

## What was tested

One candidate classifier replaces the two tree models, hand-weighted phase blend,
direct frame boost and recording correction. Features include nearby S1 and S2
frame peaks, local interval spread, forward and backward timing residuals and
spectral contrast with both local and whole-recording sound templates. Candidate
scores ignore heuristic seeds. The frame network, proposals, cycle decoder and
final correction remain. The _pair variants retain heuristic observations for
downstream S2 pairing and the existing fallback when refinement fails.

The [original study](s1-ablation.md) defines the cache, scoring and CirCor split.
Each fit uses 1,000 CirCor files and 53 manual files. The manual inputs can use
out-of-fold CNN predictions, final CNN predictions on the same training files,
or both. The latter expose the classifier to in-sample predictions, which can
inflate training scores. In that order, followed by CirCor, the relative weights
are 3/0/1 for pure, 2/5/1 for adapt and 1/1/1 for mixed. The tempo, shift and
tempooof fits use 1/3/1, 1/7/2 and 1/0/1 with up to fivefold extra weight around
changes in reference log intervals. This can also emphasize gaps. They use 240
trees versus 300 for the other fits. None closed the gap outside training.

## Reproduction

Use the original study cache and out-of-fold archive. The comparison against
the full pipeline verifies the baseline. Alternatives use cached replay. A second
fit reproduced all shared counts for every manual and Group F file at both tolerances.

    python -m research.local_s1
    python -m research.ablate_s1 outputs/abl_wide.jsonl --variants baseline adapt adapt_pair pure
    python -m research.summarize_s1_study outputs/abl_wide.jsonl --verify outputs/abl_final.jsonl > research/reports/local-s1.csv
    python -m research.ablate_s1 outputs/abl_confirm.jsonl --groups manual training-f --variants baseline pure adapt adapt_pair mixed shift shift_pair tempo tempo_pair tempooof tempooof_pair
    python -m research.local_s1_groups outputs/abl_confirm.jsonl > research/reports/local-s1-screen.csv
