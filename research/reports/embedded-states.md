# Acoustic embeddings in the temporal refiner

**Keep the earlier probability-only refiner as the research reference.**
Adding the frozen acoustic network's last hidden layer increased errors
relative to a matched control on both the local holdout and public set.
Production remains stronger for local S1 detection.

## Results

Each entry gives misses plus extra detections at ±60 ms / ±100 ms.
The last row counts opposite labels among mutually nearest matched sounds.
Lower is better. Local windows can overlap. The public total includes
CirCor and PhysioNet.

| Evaluation | Production | Previous temporal | Matched control | Embeddings |
|---|---:|---:|---:|---:|
| Local S1 outside training (54) | 300 / 254 | 905 / 795 | 1,154 / 1,026 | 1,200 / 1,068 |
| Irregular windows | 68 / 66 | 200 / 174 | 157 / 137 | 158 / 140 |
| Tempo changes | 56 / 50 | 152 / 140 | 145 / 125 | 157 / 137 |
| Public S1 (3,840) | 6,522 / 5,028 | 8,147 / 6,623 | 8,546 / 7,394 | 8,846 / 7,694 |
| PhysioNet 2016 S1 | 4,607 / 3,469 | 6,524 / 5,146 | 6,853 / 5,833 | 7,076 / 6,064 |
| CirCor S1 (862) | 1,610 / 1,266 | 1,311 / 1,173 | 1,372 / 1,248 | 1,447 / 1,321 |
| CirCor S2 | 2,345 / 1,809 | 1,319 / 1,215 | 1,310 / 1,204 | 1,374 / 1,268 |
| CirCor phase swaps | 873 / 914 | 899 / 915 | 894 / 913 | 920 / 938 |

The [CSV](embedded-states.csv) uses baseline, temporal, masked and embedded
in table order. Direct and partial are historical bare acoustic and unified
controls. Only circor_phase uses flip for direct swaps. Elsewhere flip is
a missed-event proxy.

## What changed at ±100 ms

- Local embeddings reduced misses from 515 to 454 versus the matched
  control but increased extras from 511 to 614. Sixteen files improved,
  21 worsened and 17 tied. The net change of +42 had a paired 95% interval
  of −11 to +99. Versus production the change was +814 (+387 to +1,324).
- Public S1 errors rose by 300 versus the matched control, comprising
  192 more misses and 108 more extras.
- CirCor S2 errors fell by 541 versus production (−816 to −279). The
  matched control did even better. Embeddings added 64 errors (+26 to
  +103) with identical miss counts and more extras. They also added 73
  CirCor S1 errors (+17 to +130).
- The improvement on irregular windows versus the earlier temporal model
  also appeared with the embedding inputs zeroed. It cannot be attributed
  to the embeddings.

Intervals resample 54 local recordings or 288 CirCor subjects in pairs
10,000 times with seed 42. They omit training variability. These evaluation
sets have been reused across experiments.

## Design

The [new model](../embedded_states.py) uses the 48 activations just before
the acoustic CNN's final class projection. Normalize each vector by its
root mean square with a small numerical stabilizer. Concatenate it with
the three original state probabilities and their scaled logs. A second
model masks the 48 channels at both training and inference. It has the
same input width, initialization seed, random crop and masking procedure,
20.65-second receptive field and 3,500 training updates. The CNN weights
are frozen. No pairing, timing constraints, thresholds or repairs were
added. Both models use the same contiguous argmax runs as the
[bare detector](state-baseline.md).

The [previous temporal model](temporal-states.md) trained on out-of-fold
probabilities. The archive retained only the final acoustic checkpoint.
Independently fitted networks need not align their hidden channels.
For consistent embeddings both new refiners used the final acoustic
network on its own training recordings. This may make their training
inputs easier than the held-out inputs. The masked comparison isolates
the effect of supplying hidden values under this setup. Comparing directly
to the earlier six-input model also changes training inputs and input width.

Training used 53 local and 1,000 CirCor files. Only CirCor provided S2
supervision. Local scoring used S1 only on 107 live recordings excluding
DJI 02. Public scoring used cached spectra and production seeds. The
report verified every production and previous temporal count against
earlier runs, plus CirCor S1 through both scoring paths. On five CirCor
files, shipped probabilities exactly matched the cache and both new
standalone WAV paths matched all benchmark state runs.

## Reproduce

Use the preceding temporal study's caches, per-recording scores and
weights. Train with PyTorch. Saved models and per-file scores stay in
outputs/embedded_states. Call research.embedded_states.analyze(wav) for
standalone inference with the trained weights.

~~~powershell
$env:OMP_NUM_THREADS = "4"
$env:OPENBLAS_NUM_THREADS = "1"
python -X utf8 -m research.embedded_states
python -X utf8 -m research.bench_states manual --embedded --workers 9
python -X utf8 -m research.bench_states circor --embedded --workers 7
python -X utf8 -m research.bench_states public --embedded --workers 7
python -X utf8 -m research.bench_states report --embedded
~~~
