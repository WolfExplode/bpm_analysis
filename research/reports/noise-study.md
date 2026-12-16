# Noise-aware S1 classification during exertion

Training on exercise examples recovered many missed beats. The extra acoustic
features offered little further improvement on exercise once training included
those examples. Keep the combined model experimental. It added false positives
during exercise and increased manual errors, particularly in irregular rhythms.

## Paired S1 F1 at ±100 ms

| Group | Simplified | Refit | Acoustic | Exercise | Both |
|---|---:|---:|---:|---:|---:|
| Auricle overall | 93.78% | 93.56% | 93.85% | 94.76% | 94.89% |
| Rest | 96.17% | 95.95% | 96.27% | 96.94% | 97.07% |
| Exercise | 78.18% | 77.76% | 78.65% | 82.97% | 83.11% |
| First 15 seconds | 69.47% | 68.98% | 69.78% | 72.93% | 73.19% |
| Sustained exercise | 79.80% | 79.39% | 80.29% | 84.87% | 84.97% |
| Early recovery | 95.02% | 94.97% | 95.25% | 96.35% | 96.32% |
| Exercise with tempo change (610 beats) | 76.00% | 75.02% | 75.92% | 77.70% | 79.76% |
| Manual | 99.525% | 99.526% | 99.524% | 99.438% | 99.492% |
| Manual outside training | 99.249% | 99.246% | 99.239% | 99.102% | 99.188% |
| Manual irregular windows | 94.86% | 95.23% | 94.83% | 94.17% | 94.28% |
| Manual tempo windows | 97.35% | 97.20% | 97.29% | 96.83% | 97.19% |

[Full counts and both tolerances](noise-study.csv)

Of 20,309 exercise references, the combined model missed 3,555 versus 5,676
for simplified. Extras rose from 2,492 to 3,257. In the first 15 seconds
alone, 300 fewer misses came with 222 more extras. At ±60 ms exercise F1
rose from 74.88% to 79.25%. Across all activities, false positives fell by
511, largely due to improvements at rest.

Among 55 participants with at least 20 exercise references, 45 improved,
eight worsened and two tied. The median change was +4.62 percentage points.
The pooled exercise improvement was +4.92 points (95% interval +3.42 to
+6.55). Compared with exercise training alone, adding acoustic features
removed 69 extras at the cost of three misses, +0.13 points (−0.31 to
+0.54). Intervals use 10,000 paired participant bootstrap samples of the
fixed cross-validated predictions and omit retraining variability.

Manual misses/extras rose from 350/292 to 374/313. One new file,
2026-07-13 09-32-57 DJI 02.wav, went from 367 to 411 errors, accounting
for 44 of the 45 net additional errors. The original 105 files went from
241 to 246 errors. No files were excluded. Irregular windows outside
training went from 338 to 376 errors. A useful next experiment is to lower
the weight of ECG-derived labels and measure the tradeoff on the same files.

## Design

The [earlier Auricle experiment](auricle-comparison.md) showed that motion
is common even for correctly detected beats. This study lets the existing
candidate classifier learn how much to trust a peak against its local
background. No beat is suppressed based on motion. The frame network, peak
proposals, timing priors, decoder, S2 placement and Pass 3 stay fixed.

- **Simplified** uses the frozen short_margin model. Auricle uses its saved
  predictions. Manual inference preserves double precision, since rounding
  existing features to float32 can change the tree paths.
- **Refit** retrains the same classifier with 106,888 original candidate
  examples from 53 manual and 1,000 CirCor recordings, using live manual
  labels and out-of-fold manual frame probabilities. All four refits use
  float32 input features for both fitting and inference.
- **Acoustic** adds 12 inputs to the refit. In four frequency bands of the
  existing normalized spectrogram, measure the 20th percentile, 80th minus
  20th percentile and local maximum minus the 20th percentile. The background
  spans approximately 100–1,000 ms on each side. The peak spans ±30 ms.
  The background can include neighboring heart sounds.
- **Exercise** adds Auricle exercise examples to the refit without extra
  features. The full set contains 70,318 eligible candidates (19,759 positive).
  The nearest candidate within 90 ms of each ECG proxy gets a positive label.
  Each Auricle example has half weight because the timing is approximate.
- **Both** combines the acoustic inputs and exercise examples.

Auricle uses five folds grouped by participant across all 107 sessions.
Manual comparisons use models trained on all eligible Auricle sessions.
Only PCG enters the detector. Activity codes select training examples and
evaluation windows. ECG supplies proxy labels at R + 47 ms with the original
quality masks and matching protocol. Exercise coverage is 73.1% of labeled
time. Results describe agreement with the proxy on retained windows.

All 108 manual files use current annotations. The 55 outside the original
training set include recordings used for development. The irregular and
tempo groups score only the corresponding windows on these 55 files.
The three new recordings contributed 11,512 references. The frozen baseline
reproduced the original 105 manual results at ±100 ms.

## Reproduction

Start from the [Auricle comparison](auricle-comparison.md) caches,
the original S1 study cache, frame out-of-fold archive and frozen live model.
Use a fresh outputs/noise_study directory when changing features or source data.
Training requires scikit-learn.

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "2"
python -X utf8 -m research.noise_study prepare --workers 6
python -X utf8 -m research.noise_study train --workers 7
python -X utf8 -m research.noise_study evaluate --workers 10
python -X utf8 -m research.noise_study summarize
```

The per-recording scores and pooled CSV are in outputs/noise_study.
