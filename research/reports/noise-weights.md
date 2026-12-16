# Reducing the weight of ECG-derived exercise labels

**Use 0.01 with the existing acoustic features as the next research baseline.**
It reduced both manual misses and extras relative to the frozen simplified
model while retaining 65% of the previous exercise F1 improvement. No tested
model preserved the entire exercise gain while matching manual accuracy.
Production is unchanged.

## Results at ±100 ms

The manual columns count errors (misses plus extras). The outside group is
the 55 files outside the original training set. The irregular and transition
columns cover only the corresponding windows in that group. The last two
columns use 20,309 ECG proxy beats across the Auricle exercise windows.

| Model | Manual | Outside | Irregular | Transition | Exercise F1 | Exercise misses / extras |
|---|---:|---:|---:|---:|---:|---:|
| Frozen simplified | 642 | 595 | 338 | 165 | 78.18% | 5,676 / 2,492 |
| Previous 0.50 | 687 | 643 | 376 | 175 | 83.11% | 3,555 / 3,257 |
| 0.05 | 638 | 596 | 334 | 163 | 82.35% | 3,775 / 3,312 |
| 0.05 + local | 629 | 581 | 332 | 168 | 81.96% | 3,831 / 3,425 |
| 0.01 | 599 | 558 | 321 | 161 | 81.38% | 4,102 / 3,316 |
| 0.01 + local | 598 | 553 | 319 | 154 | 81.16% | 4,051 / 3,495 |

[Paired results at both tolerances](noise-weights.csv) and [manual screening counts](noise-weights-manual.csv).
The CSV names low, light, tenth and medium denote 0.01, 0.05, 0.10 and
0.20 respectively. Both denotes the previous 0.50 model.

### Choosing a model

- **0.01** reduced manual misses from 350 to 319 and extras from 292 to 280
  across 67,650 references. Manual F1 rose from 99.525% to 99.557%.
  At ±60 ms it rose from 99.408% to 99.440%. The improvement was concentrated
  in 2026-07-13 09-32-57 DJI 02.wav (35 of 43 net errors removed).
  Outside training, six recordings improved and five worsened. Excluding that
  file from the outside group leaves just two fewer errors.
- **0.01 + local** removed one additional manual error overall. Outside training
  11 improved and three worsened, with 16 fewer errors even after excluding
  the same recording. It added 179 exercise extras relative to 0.01 while
  recovering 51 beats. These additional inputs have limited value for exercise.
- **0.05** retained 85% of the exercise gain, with one extra error outside
  training. **0.05 + local** retained 77% and removed 14 errors outside
  training, at the cost of three more errors during manual transitions.

At 0.01, exercise F1 improved for 39 of 55 participants with at least 20
references, worsened for 15 and tied for one. The pooled change was +3.20
percentage points (paired participant bootstrap 95% interval +2.13 to +4.39).
Relative to 0.50 it was −1.73 points (−2.67 to −0.87). Exercise onset rose
from 69.47% to 71.19%, sustained exercise from 79.80% to 83.30% and rest
from 96.17% to 96.57%. Exercise F1 at ±60 ms rose from 74.88% to 77.38%.
The increase in exercise extras remains a limitation.

## Method

The [previous study](noise-study.md) supplies the frozen controls, data,
quality masks, training split and single candidate classifier. The ECG examples
are weighted relative to 1.0 for original examples. Local variants use eight
additional inputs. They compare four-band peak contrast and six envelope
shape measurements with neighboring likely S1, S2 and low-confidence events
within six seconds, excluding the central 120 ms on each side. Frame
probabilities weight the templates. Low confidence is a proxy for noise
and can include real heart sounds. No ECG or activity metadata enters inference.

We screened eight models on all 108 manual recordings. The 0.20 variants
made 694 and 676 errors and the additional 0.10 variants made 657 and 659.
Only the four models with fewer than 642 errors advanced to five-fold
participant-separated Auricle testing on all 107 sessions. A follow-up
halved the decoder bonus from 1 to 0.5 on these four and the previous 0.50
model. All five increased manual errors (684–806), so we stopped that trial
at the manual screen. The half_ prefix identifies these rows.

Both benchmarks have been used for development. The bootstrap resamples
participants 10,000 times with fixed predictions. It does not account for
model selection or retraining. Auricle uses R + 47 ms proxy labels in 73.1%
of exercise time. No manual recording was excluded from the main scores.

## Reproduce

Run the previous study first, including its evaluation. Keep the same data,
manual annotations, cached features and fitted controls. Then run:

```powershell
$env:OMP_NUM_THREADS = "2"
$env:OPENBLAS_NUM_THREADS = "1"
python -X utf8 -m research.noise_weights manual --workers 6
python -X utf8 -m research.noise_weights auricle --workers 6
python -X utf8 -m research.noise_weights report
```

The results are in outputs/noise_study/weights.summary.csv and
outputs/noise_study/weight_screen.csv. The per-recording comparison is in
outputs/noise_study/weights.csv.
