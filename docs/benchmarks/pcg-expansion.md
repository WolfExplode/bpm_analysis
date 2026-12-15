# PCG benchmark expansion

## PPKE simulated fetal recordings

Run from the repo root with the research library checked out alongside it.

    python -m benchmarking.adapters.ppke > outputs/ppke.jsonl

[PPKE-ITK simulated fetal PCG](https://zenodo.org/records/20269659) supplies 330 distinct
WAVs at 1 kHz, five minutes each (27.5 hours). There are 326 distinct S1 timestamp sequences
across the 330 files. Treat these as related simulations. The adapter reads the
archives in place, uses the supplied S1 points in seconds with no fitted offset,
and excludes one S1 at or beyond the end of each file. It scores the full WAV
with the production pipeline and the shared one-to-one matcher. A failed analysis
counts as all misses. All 330 returned output at revision 79e57f2.

| Archive | Files | S1 events | F1 ±60 ms | F1 ±100 ms | Misses ±100 ms | Extras ±100 ms | Possible flips ±100 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| normal | 180 | 120,030 | 38.34% | 38.34% | 74,381 | 72,459 | 70,690 |
| noisy | 150 | 101,273 | 64.61% | 64.86% | 38,468 | 29,599 | 28,016 |
| Combined | 330 | 221,303 | 50.12% | 50.23% | 112,849 | 102,058 | 98,706 |

Pool TP, FN and FP before computing F1. A possible flip is a missed S1 with a
predicted S2 within tolerance. The supplied S1-to-S2 spacing is about 138–149 ms,
so ±100 ms windows overlap. At ±60 ms, 58,106 of 113,094 misses have a nearby
predicted S2. Inspect phase assignment before tuning. The archives use different
simulation settings, so their score difference cannot isolate the effect of noise.
Keep this stress test separate from the 3,945-recording benchmark and manual S1 gate.

## Human recordings

- Auricle has 107 sessions from 70 participants (56.74 hours by WFDB headers).
  Sampling the activity channel once per second, 103 sessions had exercise
  labels and 100 had a direct rest/exercise boundary in either direction.
  Review short clips around these boundaries for fresh manual S1 labels.
  ECG can support a separate beat-tracking check. Reserve participants before tuning.
- All six pNLF challenge WAVs match PASCAL B byte for byte. Five already score.
  Of 90 pNLF S1 interval midpoints in those five, 88 match PASCAL S1 within
  100 ms. On the excluded 178_1307989887769_D, 3 of 14 match S1 and the
  remaining 11 align with S2. Its original timing row repeats a sample index.
  Label provenance is unclear. Keep it excluded pending review. Other pNLF
  folders include fetal and maternal tracks, repeated excerpts and long gaps.
- HeartCycle supplies ECG and valve events. Springer example annotations
  mark R peaks and T-wave ends. Neither directly identifies acoustic S1 centers.
  The additional diagnosis, blood pressure, quality and sound-type labels
  cannot measure individual S1 timing. Keep ECG proxies separate as in
  [the existing library results](../../benchmarking/pcg_library_results.md).
