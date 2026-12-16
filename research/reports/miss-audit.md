# Where the 419 S1 misses went

Keep the existing candidate decoder as the simpler baseline for tuning.
The experimental path converts peak scores back into frame probabilities
and optimizes a second, more complicated timing model. Feeding those
same blended peak scores directly to the existing candidate decoder
reduced local S1 errors from 522 to 363 before final correction.

This is an event audit of the [frozen comparison](frozen.md). All 419
misses occurred in 35 of the 54 local files outside training. We used
the checked manual S1 centers only, with one-to-one matching at ±100 ms.
No annotations, weights or production behavior changed.

## How production found 292 of them

| Stage of production match | S1s |
|---|---:|
| Present in preliminary picks and retained through final output | 201 |
| Absent from preliminary picks, added by candidate selection | 51 |
| State boundary centering moved a sound into tolerance | 1 |
| Noise repair supplied the match | 39 |
| Still missed in production | 127 |

Production also missed 32 S1s the experiment detected, giving 159 misses
in total. A stage match means an S1 was within tolerance at that stage.
Of the 201 preliminary matches, 200 selected the same peak sample.
Removing the preliminary-pick indicators from the classifier lost 54
of those 201 final matches. Presence at an early stage alone does not
show the stage was necessary.

Of 252 recovered S1s matched at candidate selection, 105 selected peaks
had negative production S1 log odds. The candidate decoder can retain
a weak peak when the whole sequence scores well. It gives a selected
beat a score offset of one and penalizes interval changes. Simply
thresholding production log odds at zero yielded 400 misses and 338
extras before correction.

## Why the experiment missed them

The [cross-tabulation](miss-audit.csv) assigns one category per reference.
The first successful replay takes precedence. Replays overlap and are
diagnostic interventions, so these counts do not prove independent causes.

| First applicable observation | Misses | Found in production |
|---|---:|---:|
| One output already matched to an earlier reference | 1 | 0 |
| Remove phase blending | 87 | 80 |
| Remove both tree classifiers after removing phase alone failed | 37 | 27 |
| Remove continuity costs on period and S2 delay | 69 | 59 |
| CNN and final fused S1 evidence both at or below emission cutoff | 126 | 67 |
| CNN had an eligible position but fusion left none | 25 | 14 |
| Eligible fused evidence peaked at or below even odds | 38 | 23 |
| Positive fused evidence skipped by the joint path | 36 | 22 |
| **Total** | **419** | **292** |

Across all categories, **216** misses had no eligible S1 position at all.
The decoder emits a sound only above −2 log odds on its 20 ms grid.
For 142 the CNN-only grid also failed that cutoff. For 74 the fusion
step pushed all eligible positions below it. No change in the rhythm
prior alone can emit these 216 while the evidence and cutoff stay fixed.
Production matched 137 of them. The other 203 include the one matching
collision. Among the 69 timing replays above, 56 had a raw CNN S1
probability of at least 90% in the matching window.

Turning off continuity restored 86 matches overall, including 17 already
attributed to classifier replays, but lost 154 elsewhere. On 95 misses
an experimental S2 was within tolerance. This is an overlap indicator,
not verified S2 ground truth. The collision involved references at
14.7545 and 14.853 seconds sharing the 14.78 second prediction. Both
algorithms missed the second reference. Review the labels before
drawing a detector conclusion from this example.

## Which pieces earn their complexity?

All rows score every checked S1 in the 54 files. The first change
replaces frame fusion and joint decoding together. The next row also
restores production pairing and final timing corrections.

| Path | Misses | Extras | Errors |
|---|---:|---:|---:|
| Frozen experiment | 419 | 103 | 522 |
| Same blended peak scores, production candidate decoder | 252 | 111 | 363 |
| Same peak scores, candidate decoder and final correction | 201 | 103 | 304 |
| Full production | 159 | 95 | 254 |

Removing both production score adjustments still recovered 268 of
the 292 production-only matches. However, the simpler 304-error path
lost matches elsewhere. With all other production steps retained,
removing the frame bonus cost 43 net errors, removing the recording
bonus cost 26, and blanking preliminary-pick features cost 125.
Dropping S2 pairs before final correction cost 10 errors on one file.
This S1-only audit cannot establish whether pairs can safely be removed
for S2. These changes interact and their costs should not be summed.

For easier tuning, keep peak scoring, sequence selection and noise
repair separately measurable. Avoid adding the experimental second
timing model to production. The narrower simplification to test next
is consolidating the two score adjustments while preserving preliminary
picks and the existing decoder. Check CirCor S2 and public S1 before
changing defaults.

## Reproduce and inspect

Run `python -X utf8 -m research.miss_audit --collect` from the root
with the frozen benchmark CSV, the manual study cache and live inputs.
Use `--replay` to rerun production removals from saved traces, or no
arguments to regenerate the reports. Each original configuration's
TP, FN, FP and opposite-label overlap matched the prior counts per file.
The unchanged replay reproduced every production S1 center exactly.
The [stage CSV](miss-stages.csv) counts recovered and lost matches
relative to the experiment. Stage counts before final correction use
peak times. The unchanged and baseline rows are checks on the same path.

Recording names, times and local details stay in ignored outputs/miss_audit.
The offline review.html contains filters, three seconds of evidence around
each miss and matched-time offsets. In events.csv, *_hit columns contain
matched times in seconds or blanks. Candidate fields describe the selected
production peak when matched, otherwise the highest-scored peak within
tolerance or the nearest peak if outside. The template field includes
recording-level timing support. The curves are model scores and were
not independently verified by listening to the recordings.
