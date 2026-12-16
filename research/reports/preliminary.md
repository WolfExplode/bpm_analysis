# Preliminary classifier simplification

The simplified classifier reproduced the [current decoder baseline](decoder-check.md)
on 107 active local recordings and 3,840 public recordings. Every Pass 1
anchor list, Pass 1 pair list, Pass 2 preliminary S1 list and Pass 2 pair
list matched exactly. Every final S1 and S2 center matched as well.

## Results

Cells show misses plus extras at ±60 / ±100 ms. The last row counts direct
phase swaps. CirCor is a subset of public S1. Only local S1 was checked by
the annotator. Local S2 equality measures reproducibility only.

| Evaluation | Current | Simplified | Also disable forward penalty |
|---|---:|---:|---:|
| Local S1 outside training (54) | 300 / 254 | 300 / 254 | 300 / 254 |
| Irregular windows | 68 / 66 | 68 / 66 | 68 / 66 |
| Tempo changes | 56 / 50 | 56 / 50 | 56 / 50 |
| Public S1 (3,840) | 6,520 / 5,030 | 6,520 / 5,030 | 6,519 / 5,029 |
| CirCor S1 (862) | 1,608 / 1,266 | 1,608 / 1,266 | 1,608 / 1,266 |
| CirCor S2 | 2,348 / 1,810 | 2,348 / 1,810 | 2,349 / 1,811 |
| CirCor swaps | 874 / 914 | 874 / 914 | 874 / 914 |

The [aggregate CSV](preliminary.csv) uses baseline, simplified and no_forward.
Disabling the forward penalty changed preliminary Pass 2 S1s on 55 recordings
and pairs on 61. Final S1 centers changed on 14 recordings and S2 centers on
36. At ±100 ms it removed two public S1 extras but added one public S1 miss
and one CirCor S2 miss. We kept the penalty to preserve accuracy across tasks.

## What changed

- One rhythm curve scores ordinary, missed, forward and paired beat intervals.
  The paired path keeps its 5% tolerance.
- Lone S1 strength uses a capped ratio. The former lookup table mapped every
  point between zero and one to itself.
- Preliminary pairing computes only four timing values. State duration and
  diastole calculations stay available to later stages.
- Both pair outcomes update history in one place. The forward check has fewer
  nested conditions. The lone S1 diagnostic text is shorter.

See the [tuning notes](../../docs/native-engine.md#tuning-preliminary-s1-decisions).
The frozen models and decoder are unchanged.

## Reproduction

Run `python -m research.preliminary` with the original audio, S1 study cache
and decoder benchmark CSVs. The replay loads audio and rebuilds both
preliminary passes, checks the envelope and raw candidates against the
cache, and runs the same downstream model and correction with each set
of seeds. Frame predictions, spectra and noise segments are reused.
The current algorithm was separately replayed from audio to verify the
cached anchors and pairs before comparison. The report checks all
per-record counts against the preceding decoder study. These are development
benchmarks and do not guarantee identical behavior on unseen recordings.
