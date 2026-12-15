# Simplified S1 detection on Auricle

The simplified detector improved pooled F1 in every reported activity group.
During exercise it removed 951 misses and 554 extra detections. Of the 55
participants with at least 20 exercise references, 45 improved and 10 worsened.
The median participant change was +4.22 percentage points at ±100 ms.

These are paired ECG proxy scores across 107 sessions with 210,371 scored
references. All production counts matched the prior benchmark per session,
subset and tolerance. Exercise coverage was 73.1% of labeled time. ECG-based
scores complement the [manual evaluation](short-cycles.md), where the simplified
detector still had more errors in irregular and transition windows.

| Condition | Beats | Production ±100 ms | Simplified ±100 ms | Production ±60 ms | Simplified ±60 ms |
|---|---:|---:|---:|---:|---:|
| Overall | 210,371 | 92.66% | 93.78% | 90.98% | 92.02% |
| Rest | 109,628 | 95.46% | 96.17% | 94.30% | 94.93% |
| Exercise | 20,309 | 73.88% | 78.18% | 70.73% | 74.88% |
| First 15 s of exercise | 3,206 | 63.59% | 69.48% | 59.45% | 65.14% |
| Sustained exercise | 17,103 | 75.80% | 79.80% | 72.83% | 76.69% |
| Early recovery | 3,712 | 94.85% | 95.02% | 94.22% | 94.56% |
| All tempo changes | 24,093 | 92.94% | 94.14% | 90.90% | 91.97% |
| Exercise with tempo change | 610 | 69.42% | 76.00% | 65.47% | 70.63% |

Only ten participants supplied at least 20 exercise tempo references. Early
recovery had 38 more false positives despite 46 fewer misses. With the strict
ECG filter exercise F1 rose from 75.30% to 79.60% between detectors.

## Exercise errors at ±100 ms

| Diagnostic | Production | Simplified |
|---|---:|---:|
| No candidate near reference | 414 | 415 |
| Only weak candidates nearby | 4,490 | 3,767 |
| Positive evidence nearby, no selected anchor | 1,718 | 1,484 |
| Anchor shifted out by centering | 0 | 6 |
| Nearby anchor before final timeline | 5 | 4 |
| Total misses | 6,627 | 5,676 |
| False positives | 3,046 | 2,492 |

The leading opportunity is candidate scoring. Of the simplified misses, 5,261
had a nearby candidate. Just 1,012 had a predicted S2 nearby. These diagnostics
can overlap. Timing penalties, competing peaks and interference all warrant
inspection before adjusting scores.

## Does detecting movement help?

The existing high-frequency noise intervals covered only 6 exercise references.
The accelerometer classified 19,666 of 20,309 as elevated motion. The PCG motion
model recognized that target well (exercise ROC AUC 0.982). Its ability to
identify missed beats was much weaker. Suppressing its positive seconds at a
0.5 threshold would cover 18,160 exercise references, including 12,892 hits.

| Predictor of simplified misses | Exercise AUC | Onset AUC |
|---|---:|---:|
| Relative 2–25 Hz audio power | 0.644 | 0.666 |
| Measured motion power | 0.606 | 0.653 |
| Audio model of elevated motion | 0.602 | 0.627 |
| Audio model of miss risk | 0.715 | 0.752 |

The exercise miss rate was 443/5,079 (8.7%) in the lowest predicted risk
quartile and 2,398/5,079 (47.2%) in the highest. Among 48 participants with
at least ten hits and ten misses, median within-participant AUC was 0.635
for risk and 0.556 for motion predictions. Some of the pooled separation
therefore reflects differences between people. These exploratory models were
designed after inspecting early results. Confirm with new participants.

A useful next experiment would give the existing classifier local spectral
features and train with noisy examples containing labeled S1s. Test against
both clean and noisy manual references. Avoid discarding high-risk seconds.

## How to reproduce

Use the [Auricle benchmark](auricle.md) JSONL and the frozen
[short_margin classifier](short-cycles.md) in outputs/s1_study/live.npz.
Its SHA-256 was 885e08fa6802b9dcad1234a908747ed901b55d441978a2c6cab2d9b657e57e65.
The following commands run from the repository root. The first and third accept
--workers to adjust memory use. Keep participant-level data local.

    python -m benchmarking.auricle_compare outputs/aur_compare.jsonl
    python -m benchmarking.auricle_motion outputs/aur_motion
    python -m benchmarking.auricle_diagnostics outputs/auricle.jsonl outputs/aur_compare.jsonl outputs/aur_motion outputs/auricle_comparison.csv

The comparison replays the production detector and captures the inputs to its
S1 classifier. The simplified branch consumes the envelope peaks, audio envelope,
frame probabilities and spectra, with no Pass 1 labels or heuristic pairs.
It uses one candidate classifier with timing support, the short-cycle penalty,
centering and frame-based S2 placement. Both use the same final correction.
The comparison checks identical candidate times and verifies production S1
and S2 centers against the original run within 1 ns. The original centers are
used for scoring to avoid floating-point changes at tolerance boundaries.

Use the original session-wide matching, 47 ms offset, ECG quality mask and
constant-audio exclusions. Scores are micro-F1. Paired comparisons pool sessions
within participant and require 20 reference beats. The diagnostic counts assign
each ±100 ms miss to the latest stage with an event within tolerance. A weak
candidate has a nonpositive score after the decoder's +1 bonus, before timing
penalties. The decoder can retain weak candidates and reject strong ones.
Proximity alone does not establish that an acoustic peak is truly S1.

## Exploratory audio models

For each non-flat whole second, measure log power in six frequency bands
(2–25, 25–60, 60–120, 120–200, 200–300 and 300–500 Hz). Use each band's
deviation from its recording median and its deviation from the six-band mean.
Fit separate gradient-boosted classifiers with five folds grouped by participant.

- The movement target is summed three-axis accelerometer power in 0.5–10 Hz
  at least 10 dB above the recording median. Fit on valid seconds and evaluate
  at reference beats. Movement is a proxy for possible interference.
- The miss-risk target is whether the simplified detector missed a reference
  beat within 100 ms. Each reference contributes a training example with its
  second's audio features. Predictions require audio alone. A high score can
  reflect weak heart sounds, unusual rhythm or reference errors as well as noise.

Both pilots are retrospective. Neither changes a beat decision. ROC AUC measures
ranking, with 0.5 at chance. The pilots do not establish that acting on a
warning improves detection. No Auricle data entered the two S1 detectors.
