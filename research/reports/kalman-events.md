# Independent S1 and S2 timing after Pass 3

The most useful change was checking acoustic similarity before moving an
event. The evidence for choosing Kalman over recent median timing is weaker.
Keep this experiment outside production.

## CirCor development results

[Counts by sound](kalman-events.csv) cover 862 recordings from 288 subjects
on the [same split and scoring protocol](springer-circor.md). Errors are
pooled misses plus extras. A mistimed sound can contribute two errors.

| Method | ±60 ms errors | ±100 ms errors |
|---|---:|---:|
| Native | 3,944 | 3,066 |
| Median gap recovery | 3,943 | 3,065 |
| Kalman gap recovery | 3,937 | 3,059 |
| Median with relocation | 4,374 | 3,414 |
| Kalman with relocation | 4,327 | 3,343 |
| Median with shape check | 3,868 | 3,016 |
| Kalman with shape check | 3,855 | 3,007 |

At ±100 ms the last method improved 38 recordings, worsened 9 and tied
815. S1 errors fell from 1,268 to 1,262 and S2 from 1,798 to 1,745.
Pooled F1 rose from 95.445% to 95.534%. At ±60 ms it rose from 94.141%
to 94.275%. All updated event streams remained chronological. No two newly
proposed opposite-phase centers landed within 105 ms of one another.

The 95% paired participant bootstrap interval for errors saved at ±100 ms
was 30 to 90 versus native and −7 to 25 versus median with the same shape
check. At ±60 ms these intervals were 55 to 128 and −5 to 32 respectively.
Resample 288 sorted participant totals with replacement 5,000 times using
NumPy default_rng(42), then take the 2.5 and 97.5 percentiles of summed
paired differences. The shape check was added after seeing the initial
results on this split. These are exploratory intervals.

## Scope

Inspired by [online temporal tracking](https://iopscience.iop.org/article/10.1088/2057-1976/aea57f/meta),
the [prototype](../kalman_events.py) keeps separate event-time and period
estimates for S1 and S2. Each filter forecasts one cycle ahead. An interval
near twice the period can trigger a search for a missing peak. A moderate
timing discrepancy can trigger relocation to the strongest nearby envelope
peak. The opposite native stream vetoes close candidates. In the shape
variant, relocation requires normalized envelope similarity above 0.65
with the last three same-phase shapes and an advantage above 0.25 over
the current location. Gap additions use the peak check alone. The median
control uses up to four recent intervals with the same decision rules.

This offline experiment starts with native centers, including S2s already
conditioned on S1. It uses the next observed event to recognize gaps.
It does not implement the paper's full online detector, refine boundaries,
rebuild states or recalculate BPM. Sustained phase swaps may persist.
The next test should apply shape checking to competing S2 peaks before
Pass 3, preserve S1 anchors, and compare both predictors on fresh subjects
including rapid rate changes. Check interval error and state consistency
before deployment.

## Comparison with Huo et al.

The [paper](https://doi.org/10.1088/2057-1976/aea57f) and this experiment
both predict S1 and S2 separately and use acoustic evidence to choose
locations. The experiment tests a different algorithm. Page references
below use the 18-page library PDF.

| Stage | Huo et al. | This experiment |
|---|---|---|
| Input and initialization (p. 12) | 2 kHz PCG, first two events of each type supplied | 600 Hz native envelope and first two native centers per type |
| Prediction (pp. 5–7, eqs. 9–21) | Reference time and two asymmetric extents, period supplied as control input | Center time and period, with fixed process and measurement noise |
| Detection (pp. 7–9, eqs. 22–31) | Adaptive Fourier correlation filter trained on PCG waveforms, cosine similarity to shifted Gaussian responses | Strongest envelope peak with optional centered similarity to recent envelope shapes |
| Recovery (pp. 3–4, 13, Table 2) | Search ±25 ms, extend 10 ms each side on low confidence, threshold 0.92 | Gap or timing discrepancy, search up to ±75 ms, opposite-phase veto |
| Boundaries (pp. 9–10, eqs. 32–36) | Mann–Kendall–Sneyers search at predicted edges, ±7.5 ms | No boundary estimation |
| Feedback (pp. 8, 12–13) | Update state, waveform filter and noise covariances | Update timing estimate from native or relocated center, use later observations to recognize gaps |
| Scoring (pp. 11–12) | Onsets and offsets at ±100 ms, 872 reported CirCor recordings | Centers at ±60 and ±100 ms, 862 recordings |

Table 7 reports 96.41% CirCor F1 for the full method, 95.17% without
Kalman prediction and 91.25% without boundary refinement. A direct
replication should evaluate boundaries and distinguish supplied from
automatic initialization. The paper gives no matching file manifest.
The local release has 3,163 WAVs and 942 participant files. Its subject
counts by murmur status do not exactly reproduce the reported breakdown.

Several choices need explicit assumptions. Equation 44 omits the period
input in equation 14. Equations 25 and 28 leave the spectral normalization
unclear. Equations 46, 48 and 49 describe covariance matrices with products
that ordinarily yield vectors. Equation 49 also subtracts a state containing
extents from an observation containing absolute times. Equations 40–42
omit mixed matching cases. Keep these issues visible in any reproduction.

## Reproduction

Run `python -m research.kalman_events` from the repository root. Use
`--cached` only while engine defaults, code and recordings are unchanged.
Per-record counts go to outputs/kalman-per-record.csv.
