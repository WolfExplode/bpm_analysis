# Learned temporal refinement of acoustic states

**Keep production unchanged.** Long context reduced local holdout S1
errors by 56% versus the [direct baseline](state-baseline.md) at ±100 ms.
It also beat a same-size short-context control. It still made 541 more
local S1 errors than production. The strongest gain over production was
CirCor S2 timing.

## Misses plus extras

Each entry gives ±60 ms / ±100 ms. A displaced event can count twice.
Direct, local and temporal share the same frozen acoustic network trained
with [partial labels](unified-partial.md). The CSV also includes the
previous unified detector with its candidate classifier and timing logic.

| Evaluation | Production | Direct | Local (0.31 s) | Temporal (20.65 s) |
|---|---:|---:|---:|---:|
| Local S1 outside training (54) | 300 / 254 | 1,936 / 1,804 | 1,321 / 1,181 | 905 / 795 |
| Irregular windows | 68 / 66 | 200 / 183 | 171 / 155 | 200 / 174 |
| Tempo changes | 56 / 50 | 243 / 225 | 170 / 148 | 152 / 140 |
| Public S1 (3,840) | 6,522 / 5,028 | 13,364 / 12,196 | 9,909 / 8,529 | 8,147 / 6,623 |
| PhysioNet 2016 S1 | 4,607 / 3,469 | 11,232 / 10,230 | 8,024 / 6,810 | 6,524 / 5,146 |
| CirCor S1 (862) | 1,610 / 1,266 | 1,776 / 1,626 | 1,563 / 1,403 | 1,311 / 1,173 |
| CirCor S2 | 2,345 / 1,809 | 2,093 / 1,977 | 2,368 / 2,264 | 1,319 / 1,215 |
| CirCor phase swaps | 873 / 914 | 1,210 / 1,226 | 1,595 / 1,617 | 899 / 915 |

The [aggregate CSV](temporal-states.csv) names production baseline and
the earlier unified detector partial. Only circor_phase uses flip for
swaps among mutually nearest matched sounds. Other rows count misses
near a predicted opposite sound. Public S1 includes CirCor and PhysioNet.
Local rhythm windows can overlap.

## What the longer context changed at ±100 ms

- **Local S1.** Compared with direct, 44 files improved, five worsened
  and five tied. Misses fell from 461 to 261 and extras from 1,343 to
  534. Production had 159 misses and 95 extras. The temporal error
  change was −1,009 versus direct (95% interval −1,468 to −619),
  −386 versus local (−692 to −153) and +541 versus production
  (+228 to +923).
- **Irregular rhythms.** Temporal improved irregular windows in 15
  files versus direct and worsened four. The 0830 bike workout went
  from 27 to 65 errors in those windows, including 49 extras. The net
  change across all irregular windows was −9 (−71 to +86).
- **Public S1.** Temporal missed 519 fewer events than production but
  added 2,114 more extras. Micro F1 was 96.79% versus 97.53%.
- **CirCor.** Relative to production, temporal changed S2 errors by
  −594 (−894 to −304), S1 errors by −93 (−295 to +97) and swaps by
  +1 (−176 to +167). The data support better S2 timing but give no
  clear evidence of fewer phase swaps than production.

Paired intervals use 10,000 resamples of 54 local recordings or 288
CirCor subjects with seed 42. They omit training variability. These
holdouts have been used in earlier experiments and are development sets.

## Architecture and training

The [refiner](../temporal_states.py) reads only the sequence of three
acoustic probabilities and their scaled logs. A noncausal convolutional
network with 13 residual blocks and 32 channels predicts a new distribution
over other, S1 and S2 every 10 ms. The long model uses dilations 1 through
512 in powers of two followed by 1, 2 and 4. The control uses dilation
one throughout. Context lengths refer to the second network's theoretical
receptive field. Both models see the same first-stage acoustic context.

Train on 2,722,324 labeled frames from 53 manual recordings and 1,000
CirCor training files using out-of-fold acoustic predictions. Manual
targets supervise S1 versus everything else. Only CirCor distinguishes S2
from background. Sample 16 crops of 2,048 frames per step around random
labeled frames. Ignore padding and unlabeled targets. Randomly mask 5%
of 16-frame input blocks during training. Both runs use seed 42, 3,500
AdamW steps, a one-cycle schedule and equal class weights.

At inference the model sees the entire recording, including future
frames. Use the same contiguous argmax runs and midpoint scoring as
direct. No mask, peak selection, pairing, BPM prior, smoothing, minimum
duration, phase correction or Pass 3 runs on this path. The third label
combines systole, diastole and background. The model has no explicit
BPM output.

## Verification and reproduction

The benchmark replays production and direct and verifies prior counts
per recording. It also checks the two CirCor S1 evaluation paths agree.
Local evaluation uses 107 live recordings excluding DJI 02 and scores
only checked S1s. Public inputs use cached spectra and production seeds.
The exported NumPy models matched PyTorch on a sample. Standalone audio
analysis matched cached state runs for both models on five CirCor files.

Use the direct study's caches and controls, the partial-label acoustic
weights and its out-of-fold frame predictions. Training requires PyTorch.
Weights and per-recording CSVs stay under outputs/temporal_states. Use
`research.temporal_states.analyze(wav)` to obtain state runs from audio.

~~~powershell
$env:OMP_NUM_THREADS = "4"
$env:OPENBLAS_NUM_THREADS = "1"
python -X utf8 -m research.temporal_states
python -X utf8 -m research.bench_states manual --temporal --workers 9
python -X utf8 -m research.bench_states circor --temporal --workers 7
python -X utf8 -m research.bench_states public --temporal --workers 7
python -X utf8 -m research.bench_states report --temporal
~~~
