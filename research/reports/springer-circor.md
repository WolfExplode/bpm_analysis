# Heart sound detection on CirCor

The current engine scored 95.45% pooled S1/S2 event F1 at ±100 ms. It led
the strongest of three Springer variants by 10.23 percentage points. At
±60 ms the lead was 11.10 points. This measures sound localization. BPM
error, beat interval accuracy, sound boundaries and online latency require
separate tests.

## Paired comparison

[Per-recording counts](springer-circor.csv) cover 862 recordings from 288
participants, with 16,943 S1 and 16,755 S2 references. All entries are F1
percentages. Each tolerance applies to the event center.

| Engine | S1 ±60 | S2 ±60 | Both ±60 | S1 ±100 | S2 ±100 | Both ±100 |
|---|---:|---:|---:|---:|---:|---:|
| Native | 95.24 | 93.03 | 94.14 | 96.25 | 94.63 | 95.45 |
| Springer original training data | 84.93 | 81.14 | 83.04 | 86.79 | 83.63 | 85.22 |
| Springer PhysioNet 2016 | 81.46 | 79.23 | 80.35 | 85.21 | 82.53 | 83.87 |
| Springer CirCor training split | 80.98 | 75.50 | 78.26 | 81.92 | 78.29 | 80.11 |

At ±100 ms native missed 1,573 sounds and added 1,493. The original-data
Springer port missed 6,336 and added 3,158. Native had higher pooled F1 for
212 participants, tied for 19 and scored lower for 57. A paired bootstrap
resampling 288 participants with replacement and pooling all their recordings
gave a 95% percentile interval of +8.30 to +12.40 points for this difference
(5,000 draws, NumPy default_rng seed 42, sorted participant IDs).
This interval describes sampling variability within this cohort. The
[front-end study](front-end.md) already used this split for tuning, so it
is a development benchmark even though subjects were held out of model fitting.

The [native engine](../../docs/native-engine.md) estimates a changing rhythm,
scores candidate sounds with acoustic and phase evidence, decodes S1 cycles,
assigns S2 and repairs the timeline. The [Springer port](../../references/springer2015/springer_hsmm/run.py)
uses logistic regression and four-state duration-constrained Viterbi decoding
with one autocorrelation-based rate per recording in these runs. Retraining
its classifier on the same 1,000 CirCor recordings used for native phase
training did not close the gap. This comparison cannot isolate the effects
of rhythm tracking, learned features or repairs. Native also uses other
training data.

## Recent published comparisons

These studies used CirCor with different or incompletely specified protocols.
Their results do not establish a ranking against the paired table.

- [Online temporal tracking (2026)](https://iopscience.iop.org/article/10.1088/2057-1976/aea57f/meta)
  reports 96.41% F1. It predicts separate S1 and S2 search regions with a
  Kalman filter, updates waveform templates and refines boundaries. This is
  a candidate for a boundary benchmark. Pages 11–12 specify ±100 ms onset
  and offset evaluation, 872 reported CirCor recordings and two supplied
  events of each type per recording. Our center scores cannot be ranked
  against that result. See the [method audit](kalman-events.md#comparison-with-huo-et-al).
- [Unsupervised change detection (2025)](https://pubmed.ncbi.nlm.nih.gov/39864331/)
  reports 94.3% mean detection F1 on CirCor. Mean scores can weight short
  recordings differently from pooled counts.
- [EUSIPCO 2025](https://eurasip.org/Proceedings/Eusipco/Eusipco2025/pdfs/0001622.pdf)
  reports CNN-LSTM segmentation F1 of 92.3% on raw and 92.4% on denoised
  CirCor under subject-stratified 10-fold evaluation. Its segmentation
  metrics cannot be substituted for our event-center scores.

## Where to investigate

At ±100 ms, 538 recordings had no native errors. The 43 recordings with
the most misses plus extras contributed 1,660 of 3,066 errors (54.1%).
S2 accounted for 1,798 errors overall. Start by distinguishing sustained
phase reversals from isolated missing candidates in those files. Test
independent S2 tracking on fresh subjects. For the BPM use case, also
compare time-aligned rate error and beat interval error against ECG during
exercise and recovery.

## Reproduction

Use the [dataset setup](../../benchmarking/README.md) and Springer dependencies.
Run from the repository root with the current defaults.

```powershell
python references/springer2015/train_on_circor.py --n 1000 --seed 0 --out outputs/springer-split.npz
python -m research.compare_springer references/springer2015/springer_original.npz references/springer2015/springer_pn2016_trained.npz outputs/springer-split.npz | Out-File -Encoding ascii outputs/scores.csv
```

The seed fixes recording selection. The trainer subsamples frames with an
unseeded generator, so refitting can change the last row. The [runner](../compare_springer.py)
uses the CirCor adapter's subject split, excluding one of 863 files without
S1 labels. All scored files returned nonempty timelines. Filter predictions
to labeled windows, match each sound type separately with the shared
[one-to-one scorer](../../benchmarking/bench_scoring.py), then sum counts
before computing 2 TP / (2 TP + FP + FN). No timing offset was fitted.
The saved CSV combines three paired runs with identical native counts.
