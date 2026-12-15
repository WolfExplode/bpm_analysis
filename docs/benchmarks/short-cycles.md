# Short cycles and S1 false positives

**Keep Pass 1 and the pairing engine in production.** The candidate replacement
improved overall S1 F1, but missed more beats and added more false positives
inside both kinds of difficult interval. The prior [directional timing
experiment](transition.md) describes the simplified detector. These runs use
the latest manual references, including another change to 0336. No recording
was excluded for suspected annotation issues.

## Paired results

Each cell gives **misses / false positives** at ±100 ms. The last column
compares the new candidate with production. The [full CSV](short-cycles.csv)
includes ±60 ms, F1, possible phase flips, and file-level wins and losses.

| Cohort | Production | Previous simplified | New simplified | Error change |
|---|---:|---:|---:|---:|
| All 3,945 | 2,639 / 2,735 | 2,122 / 2,566 | 2,228 / 2,324 | −822 |
| Manual (105) | 186 / 160 | 140 / 127 | 142 / 99 | −105 |
| Manual except 0336 (104) | 135 / 88 | 133 / 116 | 137 / 95 | +9 |
| Outside training (52) | 126 / 81 | 109 / 97 | 115 / 79 | −13 |
| Exercise (8) | 27 / 30 | 21 / 20 | 20 / 18 | −19 |
| Transition recordings (33) | 106 / 71 | 101 / 90 | 107 / 72 | +2 |
| Transition intervals only | 30 / 20 | 32 / 26 | 35 / 21 | +6 |
| Irregular recordings (26) | 93 / 64 | 95 / 82 | 97 / 67 | +7 |
| Irregular intervals only | 39 / 22 | 48 / 42 | 49 / 36 | +24 |

The last five rows are overlapping subsets of the 52 manual development
recordings outside training. They have been used repeatedly to compare
variants. They cannot establish generalization to new recordings.

Manual micro F1 rose from 99.692% to 99.785% (56,138 references), but 0336
alone went from 123 errors to 9. Ten files improved and 17 regressed.
Outside training, F1 rose from 99.632% to 99.655% at ±100 ms and from
99.582% to 99.612% at ±60 ms. Eight files improved and eight regressed
at ±100 ms. Pooled F1 rose from 98.299% to 98.559%. Group F improved by
143 errors while Group C worsened by 26.

The outside-training gain of 0.023 percentage points is sensitive to the
recordings included. In 20,000 paired bootstrap resamples of the 52 files,
the middle 95% of micro F1 changes ranged from −0.064 to +0.126 percentage
points. Each draw sampled 52 sorted filenames with replacement using NumPy
default_rng(42) and pooled each detector's counts before computing F1.
This descriptive range does not adjust for variant selection.

Within irregular intervals outside training, Fast heartbeat while having
fun went from 6 misses and 4 extras to 11 and 15. This explains 16 of
the 24 net extra errors. In contrast, 0830-Fast-Heart-Bike-Workout went
from 19 to 12 errors in the same analysis. Consistent offsets of roughly
220 ms on vulpine suggest a phase disagreement with the reference. Simply
raising the detection threshold can suppress valid beats as well.

## What changed

All candidates use the frame CNN, one candidate classifier, cycle decoding,
midpoint adjustment and Pass 3. They omit Pass 1 and heuristic pairing.
The production baseline uses the original pipeline. No new weights or timing
settings are enabled in production. S2 accuracy, recovery and diagnostics
remain unvalidated.

* `centered` uses the previous frozen classifier and timing prior.
* `refit` retrains the same classifier with current labels on the original
  53 manual training recordings and 1,000 CirCor recordings. The frame
  predictions for the manual training examples are out of fold.
* `margin` uses the refit and searches for S2 peaks at least 100 ms
  after S1 and more than 80 ms before the next S1. This saved seven
  manual errors, all on training recordings.
* `short` uses the refit and subtracts 30 times the shortfall in seconds
  below 300 ms from each cycle score. Strong evidence can still support
  rapid beats. Outside training this removed 15 extras at the cost of
  15 additional misses compared with the refit.
* `short_margin` combines the two changes. This is the new simplified
  candidate in the table.

Exploratory screens also varied the short-interval penalty, timing priors
and rhythm-change cost, and tested local spectral templates and neighboring
S1 peaks with no intervening S2 evidence. Strong penalties lost exercise
beats. The selected setting favors fewer extras at similar overall F1.

Transition windows use the existing 20% median RR change across adjacent
eight-interval blocks. In a continuous labeled span with at least 16
intervals and three or more adjacent RR ratios exceeding 1.25 in either
direction, each irregular window covers the two intervals around one such
change. Matching occurs globally first. Overlapping windows count each
event once. Labels determine evaluation windows only.

## Reproduction

Reprocessing all 105 manual recordings from audio reproduced the cached
counts for every variant and production at both tolerances. A second
training run reproduced the same classifier hash.

Use the [study cache](s1-ablation.md), original out-of-fold predictions,
and the frozen transition.npz from the prior experiment. If unavailable,
omit centered with --variants refit margin short short_margin on each run.
The live.npz SHA-256 was
885e08fa6802b9dcad1234a908747ed901b55d441978a2c6cab2d9b657e57e65.

    python -X utf8 -c "from benchmarking.transition import train, CACHE; train(CACHE / 'live.npz')"
    python -X utf8 -m benchmarking.short_cycles outputs/short_all.jsonl
    python -X utf8 -m benchmarking.short_cycles outputs/short_regions.jsonl --transitions
    python -X utf8 -m benchmarking.short_cycles outputs/short_irr.jsonl --irregular
    python -X utf8 -m benchmarking.short_cycles outputs/short_audio.jsonl --audio --groups manual
    python -X utf8 -c "from benchmarking.transition import summarize; summarize('outputs/short_all.jsonl', 'outputs/short_regions.jsonl', 'docs/benchmarks/short-cycles.csv', irregular='outputs/short_irr.jsonl')"
