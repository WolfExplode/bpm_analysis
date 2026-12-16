# Recording-specific displacement uncertainty

Keep production. Adaptive timing recovered some public accuracy lost by
the [40 ms displacement model](displacement.md), at a cost on irregular
local beats. A fixed 10 ms scale achieved comparable local results and
fewer public errors.

## Results

Each entry is misses plus extras at ±60 ms / ±100 ms. Columns correspond
to baseline, offset, narrow and adaptive in the [aggregate CSV](uncertainty.csv).
The CSV also includes the previous locked control.

| Evaluation | Production | Fixed 40 ms | Fixed 10 ms | Adaptive |
|---|---:|---:|---:|---:|
| Local S1 outside training (54) | 300 / 254 | 586 / 476 | 662 / 568 | 660 / 566 |
| Irregular windows | 68 / 66 | 136 / 116 | 242 / 218 | 253 / 227 |
| Tempo changes | 56 / 50 | 82 / 76 | 107 / 101 | 113 / 105 |
| Public S1 (3,840) | 6,522 / 5,028 | 6,997 / 5,257 | 6,833 / 5,013 | 6,894 / 5,098 |
| PhysioNet S1 | 4,607 / 3,469 | 4,458 / 3,138 | 4,369 / 2,997 | 4,400 / 3,058 |
| CirCor S1 (862) | 1,610 / 1,266 | 2,235 / 1,821 | 2,164 / 1,720 | 2,191 / 1,743 |
| CirCor S2 | 2,345 / 1,809 | 2,322 / 1,918 | 2,229 / 1,839 | 2,265 / 1,861 |

CirCor phase swaps at ±100 ms were 914, 1,351, 1,268 and 1,298 respectively.
Only circor_phase uses flip for direct swaps. Local windows can overlap.
Public includes CirCor, PhysioNet and PASCAL.

At ±100 ms adaptive timing had 468 local misses and 98 extras. Production
had 159 and 95. Compared with 40 ms, adaptation increased misses by 122
and prevented 32 extras. It improved nine local files, worsened 17 and
tied 28. One recording contributed 60 of the 90 net additional errors.
Against 10 ms, eight improved, eight worsened and 38 tied. The paired
95% bootstrap interval for the change from 10 ms was −21 to +15 errors
(10,000 recording resamples, seed 42). Against production it was +139 to +519.

On public recordings, adaptation improved 164 files and worsened 94
relative to 40 ms. It prevented 204 extras but missed 45 more S1s.
Compared with 10 ms it improved 70 files and worsened 62, with 85 more
errors in total. The results give little evidence that estimating a
recording-specific scale helped beyond tightening the prior.

## Method and limitations

[Standalone detector](../uncertainty.py) function analyze(wav) returns
observed S1/S2 times, the latent trajectory and one scale in seconds.
The original CNN is frozen. A first pass uses the previous 40 ms scale.
For every complete cycle, the estimator holds nominal start, period
and S2 delay fixed and integrates acoustic evidence over possible shared
S1/S2 shifts. Each candidate Cauchy distribution is normalized on the
allowed shifts for that cycle. The estimator evaluates 49 log-spaced
scales from 5 to 320 ms, with a Gaussian prior on log2(scale / 40 ms)
of standard deviation one. The second pass uses the posterior geometric
mean scale to decode the whole path again. No labels enter inference.

The scale controls how strongly the model penalizes displacements.
The actual offsets remain on the 20 ms grid within ±100 ms. The scale
is neither a measured timing error nor a calibrated confidence interval.
The prior and grid are experimental choices. Uninformative evidence retains
the 40 ms prior center. Synthetic tests verify increasing scales with
increasing beat displacement and agreement with standalone decoding.

The median estimated scale was 5.08 ms locally and 9.81 ms publicly.
39 of 54 local files fell below 6 ms. Because the initial schedule already
fits the same acoustic evidence, residual variation can look artificially
small. One scale also cannot express a short irregular passage surrounded
by regular beats. These are possible explanations for the local misses.

The 107 live local recordings exclude DJI 02. Only checked S1 labels count
locally. S2 and swaps use CirCor only. The original CNN historically used
unchecked local S2. The holdout is a reused development set. Production
and fixed 40 ms scores matched previous per-record results, and CirCor
S1 counts agreed across both evaluation paths. Production also uses
other classifiers and corrections.

## Reproduce

Use the [displacement study](displacement.md) caches and per-record
results. Files under outputs/uncertainty include scale_ms for each model
with a displacement prior.

~~~powershell
$env:OMP_NUM_THREADS = "4"
$env:OPENBLAS_NUM_THREADS = "1"
python -X utf8 -m research.bench_states manual --uncertainty --workers 9
python -X utf8 -m research.bench_states circor --uncertainty --workers 7
python -X utf8 -m research.bench_states public --uncertainty --workers 7
python -X utf8 -m research.bench_states report --uncertainty
python -m pytest tests/test_uncertainty.py tests/test_rhythm.py tests/test_state_baseline.py tests/test_unified_s2.py tests/test_unified_check.py
~~~
