# Training the frame model on ECG-labelled EPHNOGRAM

The frame model had only heard the 53 manual recordings. EPHNOGRAM adds exercise and
rest recordings from a different device, with a simultaneous ECG that labels them
without manual work.

## Labels

[ephnogram_frames.py](../../benchmarking/ephnogram_frames.py) reuses the ECG reference
of `benchmarking/adapters/hr_band.py`. For each 30 s window it finds R-peaks, then the
window's S1 and S2 lags after R from the R-aligned PCG envelope template.

- **S1** is within 35 ms of R + S1 lag, and **S2** within 30 ms of R + S2 lag.
- A margin around each sound is ignored, because beat-to-beat timing varies.
- Cycles whose RR differs from their neighbours by more than 25% are ignored.

A window is used only if:

- its recording's PCG is noted "Good" in the database spreadsheet;
- it passes the adapter's ECG quality check;
- its template timing is physiological: S1 lag of at least 20 ms, and systole no more
  than half the cycle.

The timing rule matters. In the first build, subjects S017 and S024 had systole longer
than half the cycle in 65–70% of windows, at about 98 bpm. Their R-peak or template
timing picks the wrong event, so their "S1" labels sit on S2. Training on them taught
the model to call S2-like sounds S1. SensSmartTech errors then rose from 147 to 508:
subjects 23, 2 and 3 had S1 moved onto S2 throughout. With the rule, 1,794 of 2,074
windows remain.

## Testing on unheard subjects

The 22 EPHNOGRAM subjects with training or benchmark windows were split into two
halves, balanced by benchmark windows. For
each half, both models were retrained on the manual corpus plus that half's subjects:
the frame model, then the S1 classifier from its out-of-fold scores. Each half was then
scored only on the other half's benchmark windows.

| EPHNOGRAM, F1 at 100 ms, subjects not trained on | Before | After | Subject bootstrap 95% CI |
|---|---|---|---|
| All 550 benchmark windows | 94.23% | 94.59% | −0.22 to +1.06 |
| 427 windows with physiological ECG timing | 94.98% | 95.68% | +0.11 to +1.46 |
| Walking at constant speed (52 windows) | 85.5% | 90.3% | — |
| Bruce treadmill (159 windows) | 92.6% | 92.4% | — |

The first-build test (before the timing rule) showed a +1.8-point gain on subjects that
were trained on, against +0.45 on unheard subjects. The model learns individual hearts
far better than it generalises to new ones.

The benchmark's own reference has the same weakness. 123 of its 550 windows fail the
timing rule, which is why the second row is the fairer comparison.

## Shipped model (all subjects) on independent data

| Set | Before | After |
|---|---|---|
| CirCor, all 3,162, F1 at 60 ms / 100 ms | 92.2% / 93.6% | 93.1% / 94.3% |
| CirCor, 2,162 recordings outside the decoder tuning subset, F1 at 60 ms | 92.1% | 93.0% |
| SensSmartTech, 324 windows, F1 at 100 ms | 99.56% (147 errors) | 99.82% (59 errors) |
| SensSmartTech subject 9, errors | 38 | 2 |
| Manual corpus, 17 reserved recordings, errors | 23 | 22 |
| Manual corpus, 53 trained recordings, errors | 26 | 46 |
| Frame model alone, out-of-fold S1 F1 at 60 ms (manual corpus) | 97.3% | 98.4% |

Most of the trained-recording rise is one Difficulty 4 file, `0336-Vian-Bike-Exercise`
(1 to 13 errors).

The decoder's evidence cap stays at 1. A cap of 2 gained 0.2 points on the CirCor
tuning subset, 3 fewer SensSmartTech errors and 0.1 points on EPHNOGRAM, but added
errors on the manual corpus. All of that is within noise.
