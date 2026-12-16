# Direct acoustic state baseline

**Keep production in place.** Removing all postprocessing from the shipped
frame network increased S1 errors on 45 of 54 local holdout files and tied
on nine. Using the newer frame network reduced public errors relative to
the shipped network alone, but increased local errors further.

## Results

Each cell gives misses plus extra detections at ±60 ms / ±100 ms. A
misplaced event can count twice. The two direct columns use exactly the
same decoding. The last column shows the previous [unified pipeline](unified-partial.md)
with the same acoustic weights as Direct partial.

| Evaluation | Production | Direct shipped | Direct partial | Unified partial |
|---|---:|---:|---:|---:|
| Local S1 outside training (54) | 300 / 254 | 1,275 / 1,169 | 1,936 / 1,804 | 353 / 287 |
| Irregular windows | 68 / 66 | 154 / 140 | 200 / 183 | 104 / 96 |
| Tempo changes | 56 / 50 | 170 / 162 | 243 / 225 | 86 / 76 |
| Public S1 (3,840) | 6,522 / 5,028 | 14,721 / 13,173 | 13,364 / 12,196 | 6,368 / 4,862 |
| PhysioNet 2016 S1 | 4,607 / 3,469 | 11,365 / 10,123 | 11,232 / 10,230 | 4,708 / 3,564 |
| CirCor S1 (862) | 1,610 / 1,266 | 3,017 / 2,717 | 1,776 / 1,626 | 1,348 / 1,000 |
| CirCor S2 | 2,345 / 1,809 | 3,731 / 3,305 | 2,093 / 1,977 | 1,144 / 966 |

CirCor phase swaps at ±100 ms were 914, 1,813, 1,226 and 766 respectively.
The [CSV](state-baseline.csv) gives counts and micro F1. Model names in
column order are baseline, shipped, direct and partial. Only circor_phase
uses flip for opposite labels among mutually nearest matches. Other rows
count misses near an opposite-class prediction. Public totals include
CirCor and PhysioNet. Local difficulty windows overlap.

## What the downstream stages contribute

At ±100 ms the shipped network alone produced 285 misses and 884 extras
on the local holdout. Production produced 159 misses and 95 extras.
That puts 789 of the 915 additional errors in extra detections.
The paired 95% interval for the total increase was 505 to 1,406 errors
across 10,000 recording resamples with seed 42. This comparison removes
learned classifiers and heuristic logic together. It cannot attribute the
difference to an individual rule.

Direct partial had 461 misses and 1,343 extras locally. On public audio
it missed 1,788 S1s versus 2,453 in production but added 10,408 extras
versus 2,575. On CirCor S2 at ±100 ms it missed 450 versus 920 and added
1,527 extras versus 889. A future temporal model should track misses
and extras separately. These counts alone cannot distinguish fragmented
sounds from noise or incorrect phase labels.

## Detector and controls

[Standalone detector](../state_baseline.py) accepts a WAV path via
`analyze(wav, weights=None)`. Production audio preprocessing feeds the
frame CNN. Every 10 ms the highest probability class wins. Consecutive
frames of the same class form a run with an exclusive end index. The
event center is halfway between the first and last frame timestamps.
A one-frame run is retained. Repeated S1s, isolated S2s and unpaired
sounds are allowed. The third class, other, combines the intervals
between sounds and background. The CNN cannot label systole and
diastole separately.

No peak candidates, BPM prior, pairing, candidate or phase classifiers,
duration rules, cycle decoder, recording adaptation, S2 regression or
Pass 3 correction enter the direct paths. No new training was needed.
The shipped network historically used unverified local S2 annotations.
The partial network used only CirCor for S2 supervision.

The [benchmark](../bench_states.py) runs production on 107 live local
files excluding DJI 02. Direct paths share its acoustic inputs only.
Local scoring uses checked S1 labels only. The 54 outside training
have been used for previous comparisons. Public evaluation uses cached
spectra, shipped probabilities and production seeds. Standalone audio
runs on five CirCor files matched every cached run boundary with both
models. Production counts matched the previous benchmark per recording,
and both public and dedicated CirCor S1 scoring paths agreed.

## Reproduce

Use the preceding partial-label study's frame weights, study cache,
per-file results and live labels. Per-file outputs stay under
outputs/state_baseline. The report imports the previous unified scores.

~~~powershell
$env:OMP_NUM_THREADS = "4"
$env:OPENBLAS_NUM_THREADS = "1"
python -X utf8 -m research.bench_states manual --workers 9
python -X utf8 -m research.bench_states circor --workers 7
python -X utf8 -m research.bench_states public --workers 7
python -X utf8 -m research.bench_states report
~~~
