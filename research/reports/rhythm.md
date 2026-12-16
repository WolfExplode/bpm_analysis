# Probabilistic cycle timing with the frozen production CNN

Keep production. Smooth timing suppressed false positives on PhysioNet,
but missed many irregular local beats. Letting the timing change abruptly
recovered some of those beats at the expense of more public false positives.

## Benchmark

Each cell gives misses plus extras at ±60 ms / ±100 ms. Lower is better.
The [CSV](rhythm.csv) includes the direct CNN control, F1, misses and
extras. Production is baseline, direct CNN is shipped, smooth is rhythm
and the jump variant is robust.

| Evaluation | Production | Independent cycles | Smooth | With jumps |
|---|---:|---:|---:|---:|
| Local S1 outside training (54) | 300 / 254 | 865 / 707 | 798 / 708 | 631 / 533 |
| Irregular windows | 68 / 66 | 118 / 108 | 380 / 354 | 139 / 121 |
| Tempo changes | 56 / 50 | 103 / 89 | 146 / 140 | 92 / 88 |
| Public S1 (3,840) | 6,522 / 5,028 | 9,897 / 8,227 | 6,803 / 4,977 | 8,361 / 6,573 |
| PhysioNet S1 | 4,607 / 3,469 | 7,099 / 5,815 | 4,342 / 2,970 | 5,730 / 4,398 |
| CirCor S1 (862) | 1,610 / 1,266 | 2,475 / 2,099 | 2,160 / 1,710 | 2,318 / 1,868 |
| CirCor S2 | 2,345 / 1,809 | 2,790 / 2,302 | 2,217 / 1,825 | 2,465 / 2,055 |

CirCor S1/S2 swaps at ±100 ms were 914, 1,561, 1,245 and 1,390 in
column order. Only circor_phase uses flip for swaps among mutually nearest
matches. Other flip counts are misses near opposite-class detections.

At ±100 ms the smooth model cut public S1 extras from 2,575 to 2,213
but increased misses from 2,453 to 2,764 relative to production. Its
51-error advantage reversed at ±60 ms. The public total includes both
PhysioNet and CirCor, where changes went in opposite directions.

On the local holdout the smooth model had 611 misses and 97 extras,
against 159 and 95 in production. The jump variant had 392 misses and
141 extras. It improved 5 files, tied 23 and worsened 26 relative to
production. The paired 95% bootstrap interval for the 279 additional
errors was 123 to 462 across 10,000 recording resamples with seed 42.
Local difficulty windows can overlap. These are development comparisons.
The jump variant was added after seeing irregular-window failures.

## Model

[Offline decoder](../rhythm.py) uses a conditional probability proportional
to the exponential of summed log scores. Viterbi finds the most probable
joint sequence over the whole recording. Every 20 ms a cycle can begin,
with a duration of 260–1,800 ms and an S2 delay of 100–460 ms shorter
than the cycle. Partial cycles at either edge are allowed.

- S1 and S2 center evidence comes from the original frozen CNN. Smooth each
  probability with a 20 ms Gaussian, map p to 0.01 + 0.98p and take log odds.
  A missing sound competes at score −2. A latent cycle can persist without
  emitting either sound.
- The expected S2 delay in seconds is 0.3475 sqrt(RR) − 0.0173, fitted by
  least squares on 18,196 consecutive cycle pairs from CirCor training
  windows. For residual z in units of 40 ms the score is −log(1 + z²/2).
- Smooth timing penalizes changes by 0.45 per 20 ms of RR and 0.8 per
  20 ms of delay. Median absolute changes in training were 20 and 10 ms.
  The jump variant lets a uniform transition compete at cost 2.5.
  Independent cycles set this cost to zero. The scale, costs, grid and
  acoustic settings are modeling choices. No new CNN training or corrective
  detection rules were used.

Calling analyze(wav) returns the jump variant's observed centers and
latent cycle starts, durations and delays in seconds. Latent BPM is 60
divided by duration. The path extends through silence and can start
before time zero. It supplies no calibrated confidence. Scores above
evaluate events, not the accuracy of a continuous BPM estimate.

Only the three timing variants isolate the transition model. Production
also uses candidate and phase classifiers, recording evidence, available
local BPM hints and downstream corrections. The original CNN historically
used unchecked local S2 annotations. This study used only checked local S1
for evaluation and CirCor for S2 fitting and scoring. The 107 live local
files exclude DJI 02. Public evaluation reused cached frame probabilities
and production seeds. Production and direct CNN counts matched previous
runs per recording. Both evaluation paths agreed on CirCor S1.

## Reproduce

Use the same caches and live annotations as the [direct baseline](state-baseline.md),
including its per-record CSVs and the unified partial study CSVs. The
first command reproduces the prior statistics. The decoder uses Numba.
Per-record results go to outputs/rhythm.

~~~powershell
$env:OMP_NUM_THREADS = "4"
$env:OPENBLAS_NUM_THREADS = "1"
python -X utf8 -m research.rhythm
python -X utf8 -m research.bench_states manual --rhythm --workers 9
python -X utf8 -m research.bench_states circor --rhythm --workers 7
python -X utf8 -m research.bench_states public --rhythm --workers 7
python -X utf8 -m research.bench_states report --rhythm
~~~
