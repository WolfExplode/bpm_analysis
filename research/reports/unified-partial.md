# Unified classifier with manual S1 and CirCor S1/S2

**Keep production for now.** The retrained model improved both sounds on
held-out CirCor. It made more S1 errors on the 54 local recordings outside
training, especially in irregular rhythms and tempo changes. The annotator
only checked S1, so local recordings cannot establish S2 accuracy.

## Results

Each entry gives misses plus extra detections at ±60 ms / ±100 ms.
A misplaced event can count twice. The last row counts swapped labels
among mutually nearest matched sounds. Lower is better throughout.

| Evaluation | Production | [Previous low_cycle](unified-s2.md) | Retrained |
|---|---:|---:|---:|
| Local S1 outside training (54) | 300 / 254 | 279 / 231 | 353 / 287 |
| Irregular windows | 68 / 66 | 100 / 96 | 104 / 96 |
| Tempo changes | 56 / 50 | 66 / 62 | 86 / 76 |
| Local S1 including training (107) | 465 / 393 | 349 / 277 | 417 / 331 |
| Public S1 including CirCor (3,840) | 6,522 / 5,028 | — | 6,368 / 4,862 |
| PhysioNet 2016 S1 | 4,607 / 3,469 | — | 4,708 / 3,564 |
| PhysioNet group F S1 (108) | 1,518 / 1,154 | — | 2,174 / 1,812 |
| CirCor S1 (862) | 1,610 / 1,266 | 1,439 / 1,065 | 1,348 / 1,000 |
| CirCor S2 (862) | 2,345 / 1,809 | 1,256 / 1,064 | 1,144 / 966 |
| CirCor swaps | 873 / 914 | 734 / 765 | 735 / 766 |

At ±100 ms the local holdout had 161 misses and 126 extras, versus 159
and 95 in production. Twelve files improved, 14 worsened and 28 tied.
The 0803 bike ride went from 8 errors to 49 while the 0830 bike workout
went from 45 to 27. Group F also had many more extras (657 to 1,374).
The public total hides this regression. Subgroups overlap.

Paired 95% bootstrap intervals for the change from production at ±100 ms
were −477 to −63 for CirCor S1, −1,137 to −567 for S2 and −325 to +16 for
swaps. The local S1 interval was −81 to +160, with +1 to +64 for irregular
windows and +3 to +56 for tempo changes. Against low_cycle the CirCor S2
change was −98 (−268 to +69). The smaller difference between research
models remains uncertain. These intervals resample 288 CirCor subjects or
54 local files 10,000 times with seed 42. They omit training variability
and model selection effects.

## Training and evaluation

- Refit the frame CNN from scratch on 53 local recordings and 1,000
  CirCor training recordings. Local frames inside reviewed S1 spans use
  P(S1). Other labeled local frames use P(background) + P(S2), so moving
  an S2 within the same labeled window has no effect. Ignore unlabeled
  and noisy frames. Only CirCor distinguishes S2 from background.
- Train three models leaving out one group of sources at a time, then a
  final model on all training recordings. Each runs for 4,000 steps.
  Group by CirCor subject or the existing manual source heuristic.
  The old frame archive identifies the original training files only.
- Recompute proposals and features using out-of-fold predictions. Fit
  the binary S1 classifier on 107,086 proposals (48,404 positives) and
  the cycle delay regressor on 19,221 complete CirCor cycles. Keep the
  existing timing prior, decoder and Pass 3. No new detection rules.
- This acoustic-only fit also drops the earlier exercise proxy examples
  and changes frame training and cross-validation. The comparison cannot
  isolate the effect of removing manual S2 alone.
- Run live local audio excluding withdrawn DJI 02 and score only S1.
  Use cached spectra and envelope candidates for public recordings.
  Recompute candidate frame probabilities with the final network.
  Production counts match the earlier studies recording by recording.
  The [CSV](unified-partial.csv) includes misses, extras and hits. Only
  circor_phase uses flip for direct swaps. Other rows use the older
  missed-event proxy based on predictions.

## Reproduce

Use the same caches and live labels as the [S2 study](unified-s2.md),
including the earlier per-recording results for the report. Run frames
with PyTorch and the remaining steps with the research dependencies.
Generated weights and raw results stay under outputs/unified_partial.

~~~powershell
$env:OMP_NUM_THREADS = "4"
$env:OPENBLAS_NUM_THREADS = "1"
python -X utf8 -m research.unified_partial frames
python -X utf8 -m research.unified_partial train --workers 8
python -X utf8 -m research.unified_partial circor --workers 10
python -X utf8 -m research.unified_partial manual --workers 10
python -X utf8 -m research.unified_partial public --workers 6
python -X utf8 -m research.unified_partial report
~~~
