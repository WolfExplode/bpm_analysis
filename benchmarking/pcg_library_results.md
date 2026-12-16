# Recording adaptation on the PCG library

This comparison predates the supplemental phase classifier. For results with
that classifier enabled, see [phase discrimination](../docs/benchmarks/phase-discrimination.md).

Run from the repository root with the library checked out alongside this repository.
Both commands emit per-recording counts. The only ablation is zeroing recording_evidence.
No model training or parameter tuning was performed.

    python -m benchmarking.adapters.pcg_library > outputs/library.jsonl
    python -m benchmarking.adapters.vsmdb > outputs/vsmdb.jsonl

S1 micro-F1 in percent. Each pair goes from adaptation disabled to enabled.
Misses, extras and possible phase flips are for the enabled model at 100 ms.
Flips are missed S1s with a predicted S2 inside the tolerance, already included in misses.

| Cohort | Scored files | S1 references | F1 at 60 ms | F1 at 100 ms | Misses | Extras | Flips |
|---|---:|---:|---:|---:|---:|---:|---:|
| PhysioNet 2016 | 2873 | 84031 | 96.630 → 96.695 | 97.383 → 97.457 | 1607 | 2695 | 616 |
| training-a | 392 | 14502 | 96.711 → 96.772 | 97.270 → 97.344 | 209 | 571 | 73 |
| training-b | 368 | 3303 | 90.869 → 91.362 | 91.744 → 92.294 | 135 | 394 | 46 |
| training-c | 27 | 1808 | 92.223 → 92.711 | 94.926 → 95.251 | 83 | 89 | 56 |
| training-d | 52 | 851 | 93.775 → 93.790 | 95.172 → 95.299 | 30 | 51 | 11 |
| training-e | 1926 | 59319 | 98.526 → 98.559 | 98.946 → 98.976 | 574 | 641 | 216 |
| training-f | 108 | 4248 | 77.765 → 77.822 | 82.619 → 82.805 | 576 | 949 | 214 |
| PASCAL A | 20 | 176 | 83.938 → 84.238 | 85.492 → 85.271 | 11 | 46 | 8 |
| PASCAL B | 85 | 654 | 79.969 → 80.214 | 80.428 → 80.672 | 126 | 127 | 113 |
| VSMDB ECG proxy | 260 | 16462 | 84.146 → 84.322 | 86.336 → 86.551 | 2092 | 2374 | 701 |

PhysioNet uses hand-corrected state midpoints, excluding noisy and incomplete intervals.
280 annotation files had no usable complete S1. The six training rows partition the total.
Group F accounts for 1,525 of 4,302 errors. Start review with f0071, f0045 and f0051.

[PASCAL](https://www.peterjbentley.com/heartchallenge/index.html) uses the supplied point
locations at the WAV sample rate, scoring predictions across the full recording. One A
and five B files failed timing order, bounds or alternation checks. In an exploratory
split of B, 18 files where the median S1-to-S2 and S2-to-next-S1 intervals differed by
at most 30 ms contained 102 possible flips in 209 beats. The other 67 had 11 in 445.
Review 184_1308073010307_B and 146_1306778707532_D2 before using these labels for training.
This pattern alone cannot establish which phase assignment is correct.

[VSMDB](https://www.nature.com/articles/s41597-020-0390-1) uses supplied ECG R-peaks
plus a common 69.5 ms offset estimated from the median recording template lag.
Five sessions had peaks beyond the PCG length. Zero placeholders and half a second at
each edge were excluded. This is a separate beat-tracking check with mixed sensor sites.
