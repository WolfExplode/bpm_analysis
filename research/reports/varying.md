# Time-varying displacement uncertainty

Keep production. Allowing the scale to change within recordings recovered
many irregular beats compared with one scale per recording. Fixed 40 ms
still had fewer local errors at ±100 ms and fixed 10 ms did better publicly.

## Benchmark

Misses plus extras at ±60 ms / ±100 ms. The [CSV](varying.csv) uses baseline,
offset, narrow, adaptive, matched and varying in table order.

| Evaluation | Production | 40 ms | 10 ms | Recording | Matched mean | Varying |
|---|---:|---:|---:|---:|---:|---:|
| Local S1 outside training (54) | 300 / 254 | 586 / 476 | 662 / 568 | 660 / 566 | 665 / 571 | 577 / 483 |
| Irregular windows | 68 / 66 | 136 / 116 | 242 / 218 | 253 / 227 | 251 / 225 | 154 / 130 |
| Tempo changes | 56 / 50 | 82 / 76 | 107 / 101 | 113 / 105 | 112 / 104 | 93 / 87 |
| Public S1 (3,840) | 6,522 / 5,028 | 6,997 / 5,257 | 6,833 / 5,013 | 6,894 / 5,098 | 6,937 / 5,131 | 6,973 / 5,159 |
| PhysioNet S1 | 4,607 / 3,469 | 4,458 / 3,138 | 4,369 / 2,997 | 4,400 / 3,058 | 4,436 / 3,086 | 4,419 / 3,069 |
| CirCor S1 (862) | 1,610 / 1,266 | 2,235 / 1,821 | 2,164 / 1,720 | 2,191 / 1,743 | 2,198 / 1,748 | 2,251 / 1,793 |
| CirCor S2 | 2,345 / 1,809 | 2,322 / 1,918 | 2,229 / 1,839 | 2,265 / 1,861 | 2,272 / 1,870 | 2,298 / 1,894 |

CirCor phase swaps at ±100 ms were 914, 1,351, 1,268, 1,298, 1,302
and 1,341 respectively. Only circor_phase measures direct swaps.

At ±100 ms the varying model reduced local misses from 468 to 362 and
increased extras from 98 to 121 compared with recording-wide uncertainty.
Ten files improved, four worsened and 40 tied. One file accounted for
62 of 83 net errors avoided. The paired 95% bootstrap interval for the
change was −234 to +17 errors (10,000 recording resamples, seed 42).
In irregular windows eight files improved and none worsened (−241 to −13).
Compared with the matched mean, varying the scale saved 88 local errors
but added 28 public errors. Production had 159 local misses and 95 extras.

## Method

[analyze_varying](../uncertainty.py) returns sound centers, the refined
cycle trajectory and a displacement scale per refined cycle in seconds.
The original frozen CNN and [first-pass likelihood](uncertainty.md) are
unchanged. An offline hidden Markov model retains its scale or draws
from the original prior with probability 1/12 per cycle, an experimental
choice. Forward-backward smoothing supplies the posterior geometric mean
scale for each cycle. Linear interpolation provides costs for every possible
nominal start on the 20 ms grid, extending endpoint values at the edges.
The decoder uses the same costs during traceback. The matched control
holds the geometric mean of the refined cycle scales constant. Both rows
store this mean in scale_ms. The scale sets a displacement penalty and
does not measure calibrated BPM confidence.

Synthetic tests checked recovery after an irregular passage, agreement
with the recording-wide model at zero redraw probability, and equality
of fixed and flat time-varying penalties. The benchmark reruns production
and the two new variants, imports the preceding per-file controls and
checks production counts and both CirCor S1 scoring paths. Only S1 was
scored locally. The 107 live files exclude DJI 02. Local windows overlap
and the 54 outside training are reused development data. Public includes
PhysioNet and CirCor. Only CirCor supplied S2 and swap evaluation.

## Reproduce

Use the [preceding study](uncertainty.md) caches and per-file results.
New per-file outputs are under outputs/varying.

~~~powershell
$env:OMP_NUM_THREADS = "4"
$env:OPENBLAS_NUM_THREADS = "1"
python -X utf8 -m research.bench_states manual --varying --workers 9
python -X utf8 -m research.bench_states circor --varying --workers 7
python -X utf8 -m research.bench_states public --varying --workers 7
python -X utf8 -m research.bench_states report --varying
~~~
