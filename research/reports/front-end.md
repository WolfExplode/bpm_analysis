# Preprocessing and S1 candidate extraction

Two existing [defaults](../../pcg/engine/config.py) changed. Raising the
rolling trough quantile from 0.25 to 0.30 raises the estimated height floor
for raw peaks. Raising the frame S1 threshold from 0.30 to 0.36 limits
additional candidates contributed by the acoustic model. Classifier
weights, timing rules, candidate placement and filtering are unchanged.

## Results

Each cell gives misses plus extras at ±60 / ±100 ms, except for the direct
phase swap row. CirCor is included in public S1. Irregular and tempo-change
windows are subsets of the local recordings outside training.

| Evaluation | Previous | New |
|---|---:|---:|
| Local S1 outside training (54) | 300 / 254 | 300 / 250 |
| Irregular windows | 68 / 66 | 69 / 65 |
| Tempo changes | 56 / 50 | 57 / 49 |
| All local S1 (107) | 465 / 393 | 467 / 389 |
| Public S1 (3,840) | 6,520 / 5,030 | 6,497 / 5,001 |
| CirCor S1 (862) | 1,608 / 1,266 | 1,612 / 1,268 |
| CirCor S2 | 2,348 / 1,810 | 2,332 / 1,798 |
| CirCor phase swaps | 874 / 914 | 876 / 917 |

At ±100 ms, local S1 misses fell from 159 to 156 and extras from 95 to 94
outside training. Three recordings improved and 51 tied. Public S1 misses
fell by ten and extras by nineteen, with 35 recordings improving and 31
worsening. CirCor S2 misses and extras each fell by six. Manual S2 timing
was never scored. The withdrawn DJI 02 recording was excluded.

The [paired scores](front-combined.csv) also exclude the earlier sensitivity
sample in rows ending in `_unscreened`. At ±100 ms the remaining 38 local
files improved from 128 to 126 S1 errors, the remaining public files from
4,898 to 4,877 and the remaining CirCor S2 files from 1,686 to 1,684.
At ±60 ms the remaining local files worsened from 160 to 162. Most of the
S2 gain at ±100 ms came from the earlier sample. These data have been used
repeatedly during development. Small changes on a few recordings do not
establish an improvement on new recordings.

## Alternatives

The selection prioritized local S1 outside training and public S1 at both
tolerances, then CirCor S2. The table shows selected comparisons at ±100 ms.
The linked CSVs include every variant at both tolerances.

| Setting | Local S1 | Public S1 | CirCor S2 |
|---|---:|---:|---:|
| Previous | 254 | 5,030 | 1,810 |
| Low cutoff 24 Hz | 271 | 4,950 | 1,719 |
| Low cutoff 27 Hz | 273 | 4,993 | 1,789 |
| Peak spacing 120 ms | 277 | 5,015 | 1,730 |
| Low cutoff 24 Hz and spacing 120 ms | 279 | 4,937 | 1,634 |
| Peak centering window 180 ms | 250 | 5,062 | 1,837 |
| Noise floor quantile 0.30 | 254 | 5,019 | 1,801 |
| Direct frame times at threshold 0.30 | 272 | 5,088 | 1,825 |
| Frame threshold 0.20 | 269 | 4,996 | 1,787 |
| Frame threshold 0.36 | 250 | 5,010 | 1,807 |
| Frame threshold 0.60 | 288 | 4,981 | 1,818 |
| **Noise floor 0.30 and frame threshold 0.36** | **250** | **5,001** | **1,798** |

The lower cutoff and wider spacing had the largest public gains but added
61 local S1 errors at ±60 ms. Keeping the existing envelope alignment also
beat placing additional candidates directly at the frame probability peaks.

## Reproduction

Run [the study](../front_end.py) with the pre-change S1 study cache and
`outputs/sensitivity-benchmark/scores.csv` from the
[sensitivity study](sensitivity.md). Both should be generated with the
previous 0.25 noise floor quantile and 0.30 frame threshold. The script
checks the previous per-record scores and matching recording sets before
writing aggregate reports. Historical caches retain the old preliminary
seeds. Regenerate them with the new defaults for subsequent studies.

```powershell
python -m research.front_end
python -m research.front_end --mode frames
python -m research.front_end --mode placement
python -m research.front_end --mode combined
```

The [preprocessing sweep](front-end.csv) reruns preliminary classification
and correction. Changes to the audio band also rerun the frame network.
The [higher thresholds](frame-threshold.csv) and [lower thresholds and direct
placement](frame-placement.csv) reuse frozen predictions and earlier seeds.
The combined run uses the native pipeline from WAV for the new settings.
The CSV columns `better` and `worse` count recordings by change in the
row's metric. Only `circor_phase` uses phase swaps as its metric.
