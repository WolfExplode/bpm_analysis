# Separating underlying rhythm from individual beat timing

Keep production. Allowing a beat to move recovered irregular beats locally
but also increased extra detections on public audio.

## Results

Misses plus extras at ±60 ms / ±100 ms. The [CSV](displacement.csv)
also includes the previous smooth and flexible models (rhythm and robust).
Columns here are baseline, locked, offset and offset_jump.

| Evaluation | Production | Zero offset | Offset | Offset with jumps |
|---|---:|---:|---:|---:|
| Local S1 outside training (54) | 300 / 254 | 800 / 710 | 586 / 476 | 623 / 515 |
| Irregular windows | 68 / 66 | 381 / 355 | 136 / 116 | 131 / 111 |
| Tempo changes | 56 / 50 | 146 / 140 | 82 / 76 | 92 / 88 |
| Public S1 (3,840) | 6,522 / 5,028 | 6,801 / 4,973 | 6,997 / 5,257 | 8,357 / 6,667 |
| PhysioNet S1 | 4,607 / 3,469 | 4,341 / 2,969 | 4,458 / 3,138 | 5,764 / 4,478 |
| CirCor S1 (862) | 1,610 / 1,266 | 2,159 / 1,707 | 2,235 / 1,821 | 2,284 / 1,886 |
| CirCor S2 | 2,345 / 1,809 | 2,218 / 1,826 | 2,322 / 1,918 | 2,466 / 2,064 |

CirCor phase swaps at ±100 ms were 914, 1,244, 1,351 and 1,405 in
column order. Only circor_phase uses flip for directly matched swaps.

At ±100 ms the offset model reduced local misses from 613 to 346
and increased extras from 97 to 130 against the zero-offset control.
It improved 19 files, tied 26 and worsened nine. One recording accounted
for 188 of the 234 net errors avoided. The paired 95% bootstrap interval
for the change in errors was −647 to +1 across 10,000 recording resamples
(seed 42). Against production the offset model had 222 additional errors
(95% interval +88 to +383), including 187 additional misses.

On public audio, allowing displacement prevented 168 misses but added
452 extras against the matched control. PhysioNet still beat production
at both tolerances. CirCor S1 and S2 declined at ±100 ms. Public includes
both sets. Local difficulty windows can overlap.

## What changed

[Decoder](../rhythm.py) function analyze_offsets(wav) returns observed
centers and a trajectory in seconds. Each row gives nominal S1 time t,
underlying period R, S2 delay D and displacement u. The next nominal
beat starts at t + R. The two sound times are t + u and t + u + D.
Underlying BPM is 60 / R. Both sounds can still be missing.

The offline Viterbi search jointly optimizes these quantities with the
[previous priors and acoustic scores](rhythm.md). The offset cost is
log(1 + (u / 0.04)²) on a 20 ms grid from −100 to +100 ms. The scale
and range are experimental choices. A cycle owns the interval from
t − 100 ms up to, but excluding, t + R − 100 ms so neighboring pairs
stay ordered. The zero-offset control uses identical boundaries with u
fixed at zero. The previous smooth model used boundaries at t and t + R
and scored 708 local and 4,977 public S1 errors at ±100 ms. Only the
jump variant caps the joint transition penalty at 2.5.

Synthetic tests with one beat 100 ms early or 80 ms late retained a
100 BPM latent rhythm. A sustained 100 to 75 BPM change shifted the
estimated period. Real recordings have event labels and lack an independent
underlying BPM reference. These tests do not establish real-world
accuracy of the latent trajectory, especially through silence.

The original frozen CNN historically used unchecked local S2 timings.
No models were retrained. The 107 live local recordings exclude DJI 02
and were scored only on checked S1. The 54 outside training are a reused
development set. S2 and swaps use CirCor only. Production also uses other
classifiers and corrections. Its per-record scores matched earlier runs,
and both CirCor S1 scoring paths agreed.

## Reproduce

Use the [rhythm study](rhythm.md) caches and per-record results.
The benchmark writes per-file scores to outputs/displacement.

~~~powershell
$env:OMP_NUM_THREADS = "4"
$env:OPENBLAS_NUM_THREADS = "1"
python -X utf8 -m research.bench_states manual --displacement --workers 9
python -X utf8 -m research.bench_states circor --displacement --workers 7
python -X utf8 -m research.bench_states public --displacement --workers 7
python -X utf8 -m research.bench_states report --displacement
python -m pytest tests/test_rhythm.py tests/test_state_baseline.py
~~~
