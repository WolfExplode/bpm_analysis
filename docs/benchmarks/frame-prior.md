# Can frame timing replace both heuristic passes?

**Keep the current default.** The strongest experimental detector improved
pooled S1 F1 and every public dataset at ±100 ms. It also improved the manual
total, but one training recording accounted for more than that entire gain.
The other 104 manual recordings had 34 additional errors. Transition and
irregular recordings outside training also regressed.

## What changed

The [experiment](../../benchmarking/frame_prior.py) starts with the same
envelope peaks and CNN probabilities as the default detector. The candidate
extractor is now a standalone function. No experimental variant calls Pass 1,
the heuristic pairing engine or the lone-S1 validator. The existing classifier
weights and default pipeline are unchanged.

The local heart-rate estimate comes from the strongest autocorrelation lag
of the CNN S1 signal between 250 ms and 1.6 s, measured once a second over
up to eight seconds and median filtered. For each candidate we sample the
S1 and S2 probabilities one estimated cycle before and after it. Each
sample allows 40 ms of timing error. Missing evidence contributes zero.
The decoder can still accept irregular intervals.

The strongest variant averages the native candidate score with all heuristic
S1 flags off and the score of the earlier independent context model. It adds
the average adjacent S1 evidence and subtracts the average adjacent S2 evidence.
After sequence decoding, each cycle uses the envelope peak with strongest
CNN S2 support of at least 0.5 between 65 and 450 ms after S1 and before
the next S1. Pass 3 handles missing S2s and noise repair as usual.

This removes the two heuristic passes but retains the original sound and
phase ensembles and adds a context ensemble. The simpler native-only
alternatives below do not require extra weights. This comparison covers S1
centers. It does not validate S2 accuracy, recovery timing, heart-rate
summaries or replacement of the original diagnostic plots.

## Results

[Full counts, recording changes and overlapping subgroups](frame-prior.csv)
use the same one-to-one scoring as the [ablation study](s1-ablation.md).
Errors are misses plus extras. F1 is pooled over beats within each row.
Group F is part of PhysioNet. Manual subsets overlap.

| ±100 ms | Files | Default F1 | Best experimental F1 | Error change | Better / worse files |
|---|---:|---:|---:|---:|---:|
| All | 3,945 | 98.302% | 98.519% | −687 | 343 / 113 |
| Manual | 105 | 99.701% | 99.733% | −36 | 10 / 20 |
| Manual outside training | 52 | 99.632% | 99.623% | +5 | 8 / 12 |
| Manual excluding 0336 | 104 | 99.795% | 99.764% | +34 | 9 / 20 |
| Exercise | 18 | 99.465% | 99.676% | −68 | 4 / 5 |
| Irregular | 54 | 99.541% | 99.576% | −22 | 4 / 16 |
| Transitions | 58 | 99.716% | 99.669% | +32 | 6 / 15 |
| CirCor | 862 | 96.259% | 96.564% | −103 | 55 / 26 |
| PhysioNet 2016 | 2,873 | 97.938% | 98.259% | −543 | 274 / 67 |
| Group F | 108 | 86.668% | 88.758% | −183 | 52 / 8 |
| PASCAL A | 20 | 88.298% | 89.067% | −3 | 2 / 0 |
| PASCAL B | 85 | 80.949% | 81.073% | −2 | 2 / 0 |

At ±60 ms pooled F1 rose from 97.812% to 98.023%. Manual F1 rose from
99.653% to 99.665%, while the 52 files outside training fell from 99.582%
to 99.559% (13 extra errors).

At ±100 ms, the 105 manual files went from 182 misses and 154 extras to
178 misses and 122 extras. On 0336-Vian-Bike-Exercise alone, errors fell
from 113 to 43. Outside training, 0830-Fast-Heart-Bike-Workout improved
from 45 to 33, while Fast heartbeat while having fun went from 16 to 28.
Among the 52 files, exercise saved eight errors, irregular rhythms added
21 and transitions added 19. These counts measure agreement with the live
annotations. No disputed labels were changed or excluded from primary scoring.

## Which parts helped?

| Variant | Change from native classifier without heuristic flags | Pooled error change vs default | Manual | Outside training |
|---|---|---:|---:|---:|
| raw | No initial S1 labels | −7 | +5 | +36 |
| frame | Set labels using CNN S1 probability ≥0.5 | +571 | +77 | +81 |
| periodic | Set labels using CNN probability plus half the adjacent S1 support ≥0.6 | +506 | +60 | +64 |
| raw_boost | Add adjacent S1 support to the score | −78 | −8 | +30 |
| raw_center | Add twice the support minus 0.5 | −144 | −4 | +32 |
| context | Independent context classifier alone | −369 | +36 | +48 |
| context_blend | Average native and context scores | −517 | −20 | +6 |
| combined_contrast | Average both scores and add adjacent S1 minus S2 support | −687 | −36 | +5 |

Relative to the average alone, adjacent phase evidence saved another 170
errors pooled and 16 on manual recordings. These exploratory results include
model selection on the evaluation data. The 52 files outside the manual
training archive are development checks. They do not constitute an untouched
test set. The context model predates the latest manual annotation corrections.

## Reproduction

From the repository root, use the existing study cache, including
`outputs/s1_study/independent_context.npz` from the previous study.
Its SHA-256 is `6def5a8032a8ece4aae04e41ad0c4ae61178099fce8a769df422fa7f459b6aa2`.
The cache supplies public references. Manual references are loaded from
`inputs` on every run. The audio run recomputes preprocessing,
candidates and CNN outputs and runs the full default pipeline for comparison.
Across all 3,945 recordings, the baseline and combined_contrast scores
from audio matched the cached comparison file by file at both tolerances.
We screened additional thresholds, score weights and envelope-based labels
on the manual and Group F sets. The CSV reports the eight main comparisons
with complete coverage.

```powershell
python -m benchmarking.frame_prior outputs/frame_prior.jsonl
python -m benchmarking.summarize_s1_study outputs/frame_prior.jsonl
python -m benchmarking.frame_prior outputs/frame_audio.jsonl --audio --variants combined_contrast
```

If rebuilding from scratch, run `python -m benchmarking.cache_s1_study` and
`python -m benchmarking.fit_ablation --context` with the original out-of-fold
frame archive. Retraining with revised annotations can change the weights.
