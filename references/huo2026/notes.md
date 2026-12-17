# Huo et al. (2026) — Reference Implementation & Verification Audit

Standalone reference implementation and empirical verification of:

> Y. Huo, X. Zhang, Y. Ni, F. Zhao, and X. Yan, *"Online heart sound segmentation as temporal tracking: a closed-loop prediction–detection–update framework,"* Biomedical Physics & Engineering Express 12 (2026) 055038. DOI: `10.1088/2057-1976/aea57f`.

## Algorithm Summary

Huo et al. formulate S1 and S2 segmentation as **two independent 1D temporal target trackers** initialized from the **first two ground-truth S1 events and first two ground-truth S2 events** of each recording (Section 3.4, p. 13). Each tracker maintains a 3-element state vector:

$$X_k = [t_{\text{ref}}(k),\ w_l(k),\ w_r(k)]^T$$

representing a characteristic waveform extremum (`t_ref`) and its asymmetric left/right extents (`onset = t_ref - w_l`, `offset = t_ref + w_r`), running a closed loop per cardiac cycle:

1. **Prediction (Kalman filter, Eqs. 10–15):** $X'_{k+1} = X_k + [T, 0, 0]^T$, $P'_{k+1} = P_k + Q_k$.
2. **Reference-point detection (Adaptive correlation filter, Eqs. 22–31):** A 1D frequency-domain MOSSE filter trained against a Gaussian ideal response $g$ evaluates shifted candidate segments within a local search window ($\pm 25\text{ ms}$, Table 2). Confidence is the maximum normalized correlation $\rho$ (Eqs. 30–31). If $\max \rho < \tau = 0.92$, the search expands by $\pm 10\text{ ms}$ on each side (total $\pm 35\text{ ms}$).
3. **Boundary refinement (Mann–Kendall–Sneyers test, Eqs. 32–36):** Progressive ($UF$) and retrograde ($UB$) rank statistics are computed within $\pm 7.5\text{ ms}$ around the nominal onset and offset; valid $UF/UB$ intersections inside $|Z| \le 1.96$ are averaged to produce the measured onset and offset.
4. **Model update (Eqs. 16–18, 26–28, Section 3.4):** The measurement vector $Z_{k+1} = [t_{\text{de}}, t_{\text{onset}}, t_{\text{offset}}]^T$ updates the Kalman state, moving-average adaptive covariances $Q_k, R_k$ ($N_{\max}=5, \alpha=0.2$), and recursive correlation filter ($\eta = 0.10$).

## Verification Against Paper Figures & Ambiguity Audit

### Figure verification on PhysioNet `a0001`
- **Figure 7(b) MKS boundary refinement:** On `a0001`'s first S2 offset (`0.8390 s`, $\pm 7.5\text{ ms}$), our `mks.py` detects three intersections at `0.8315, 0.8425, 0.8464 s` (mean **`0.8401 s`**), matching the paper's published `0.8321, 0.8430, 0.8465 s` (mean **`0.8405 s`**) within 1 sample (`0.5 ms`, MATLAB 1-based indexing). This confirms MKS operates directly on the raw/z-scored 2 kHz waveform.
- **Figure 6(a)–(d) Correlation filter:** On `a0001`'s fourth S1 (`3.3895 s`), our regularized per-bin MOSSE filter localizes `t_ref` to `-0.5 ms` with confidence `0.994` (matching Fig. 6(b), $C_{\text{S1}}^{(4)} \approx 1.00$).

### Paper ambiguities and mathematical/reporting discrepancies
1. **Correlation filter denominator (Eq. 25 vs Eq. 28):** Eq. (25) writes a per-frequency-bin MOSSE denominator ($\sum X^{(i)} I \overline{X^{(i)}}$), whereas Eq. (28) writes a scalar $\ell_2$ norm $\|X^{(k)}\|_2^2$. Without per-bin division and ridge regularization (`filter_reg`), AC-coupled PCG waveforms suffer severe DC/low-frequency blow-up against the positive Gaussian target $g$. We evaluate both `huo_faithful` (regularized per-bin MOSSE + Hann/zero-mean + Pearson) and `huo_literal` (scalar Eq. 28 + literal cosine).
2. **Unspecified period $T$ update:** Eq. (10) treats $T$ as a fixed scalar, while Section 3.7 (`w/o Kalman prediction`) says the ablation replaces dynamic prediction with fixed initial $T_0$. We test 5-beat median (`med5`, default in `huo_faithful`), `last`, `ema`, and `fixed`.
3. **Initialization equations (Eqs. 44, 46, 48, 49):** Eq. (44) omits the control input $u_1 = [T, 0, 0]^T$ from Eq. (14); Eqs. (46) and (48) omit transposes on outer/elementwise squared residuals; Eq. (49) subtracts state vector $\hat{X}_{2|2} = [t_{\text{ref}}, w_l, w_r]^T$ from measurement vector $Z_2 = [t_{\text{ref}}, t_{\text{onset}}, t_{\text{offset}}]^T$ (mismatched units/coordinates).
4. **Dataset count mismatch on CirCor (Section 3.1):** The paper states CirCor v1.0.3 training set contains *"872 recordings: 693 without murmurs and 179 with murmurs"*, whereas CirCor v1.0.3 `training_data` actually contains **3,163 recordings from 942 subjects** (~695 absent + 179 present = 874 subjects excluding Unknown).
5. **Table 4 arithmetic typo:** Table 4 reports `SE = 98.50%`, `P+ = 98.50%`, `F1 = 98.08%`; the harmonic mean of two equal numbers cannot be smaller than both. Table 3's weighted average implies `P+ ≈ 97.64%`.

## Paired Benchmark Results

All engines are scored on the **exact same post-seed events** (from event #3 onward for S1 and S2) within labeled windows, using both Huo 2026's **onset + offset $\pm 100\text{ ms}$** metric and our repository's **center $\pm 60\text{ ms}$ / $\pm 100\text{ ms}$** metrics. Note that **Native runs 100% automatically with zero ground-truth seeds**, whereas every Huo 2026 variant and oracle receives the first two ground-truth S1 and first two ground-truth S2 spans of every recording.

### 1. PhysioNet/CinC Challenge 2016 (2,873 hand-corrected recordings)

| Method | Seeds? | Onset+Offset ±100 ms F1 | Center ±60 ms F1 | Center ±100 ms F1 | Normal (Bnd ±100) | Abnormal (Bnd ±100) |
|---|---:|---:|---:|---:|---:|---:|
| **Native engine** | **No** | **97.21%** | **95.91%** | **97.35%** | **98.31%** | **92.84%** |
| Huo 2026 (published claim, Table 4) | 2 S1 + 2 S2 | *98.08%* | — | — | *98.31%* | *97.17%* |
| `huo_faithful` (Table 2: ±25 + ±10 ms) | 2 S1 + 2 S2 | 48.65% | 39.06% | 48.69% | 50.95% | 39.47% |
| `huo_literal` (scalar Eq. 28 + cosine) | 2 S1 + 2 S2 | 41.64% | 29.62% | 41.63% | 43.25% | 35.24% |
| `ablation_no_kalman` (fixed $T_0$) | 2 S1 + 2 S2 | 43.50% | 33.21% | 43.50% | — | — |
| `ablation_no_recovery` (±25 ms only) | 2 S1 + 2 S2 | 46.06% | 35.69% | 46.09% | — | — |
| `ablation_no_adaptation` ($\eta=0$) | 2 S1 + 2 S2 | 47.97% | 37.98% | 48.02% | — | — |
| `ablation_no_cov_update` ($\alpha=0$) | 2 S1 + 2 S2 | 48.55% | 38.96% | 48.59% | — | — |
| `ablation_no_mks` (no ±7.5 ms MKS) | 2 S1 + 2 S2 | 48.80% | 39.27% | 48.82% | — | — |
| `steelman_75ms` (±50 + ±25 ms) | 2 S1 + 2 S2 | 55.68% | 48.25% | 55.72% | — | — |
| `steelman_150ms` (±100 + ±50 ms) | 2 S1 + 2 S2 | 58.15% | 51.31% | 58.22% | — | — |
| `steelman_150ms_energy` (+0.35 RMS weight) | 2 S1 + 2 S2 | 75.86% | 73.34% | 75.95% | 78.39% | 65.81% |
| Coasting oracle ±35 ms *(holds prediction on a miss)* | 2 S1 + 2 S2 | 47.52% | 37.37% | 47.54% | 49.54% | 39.46% |
| Coasting oracle ±35 ms, fixed $T_0$ | 2 S1 + 2 S2 | 43.17% | 32.39% | 43.19% | — | — |
| Coasting oracle ±100 ms | 2 S1 + 2 S2 | 83.65% | 83.34% | 83.34% | 85.87% | 74.83% |

### 2. CirCor DigiScope v1.0.3 (862 held-out subjects & all 3,162 recordings)

| Method | Seeds? | Held-out 862 (Bnd ±100) | Held-out 862 (Center ±60) | All 3,162 (Bnd ±100) | Murmur Absent (All) | Murmur Present (All) |
|---|---:|---:|---:|---:|---:|---:|
| **Native engine** | **No** | **95.37%** | **94.37%** | **96.01%** | **96.85%** | **93.92%** |
| Springer 2015 (`springer_original`, center) | No | — | 83.04% | — | — | — |
| Huo 2026 (published claim, Table 5, "872 recs") | 2 S1 + 2 S2 | — | — | *96.41%* | *96.80%* | *94.86%* |
| `huo_faithful` (Table 2: ±25 + ±10 ms) | 2 S1 + 2 S2 | 52.15% | 39.78% | 51.08% | 50.61% | 52.00% |
| `huo_literal` | 2 S1 + 2 S2 | 46.74% | 33.10% | 46.40% | 45.99% | 46.95% |
| `ablation_no_kalman` (fixed $T_0$) | 2 S1 + 2 S2 | 50.37% | 37.97% | 48.83% | — | — |
| `ablation_no_mks` (no ±7.5 ms MKS) | 2 S1 + 2 S2 | 52.33% | 39.86% | 51.09% | — | — |
| `steelman_150ms` (±100 + ±50 ms) | 2 S1 + 2 S2 | 53.44% | 42.44% | 52.63% | — | — |
| `steelman_150ms_energy` (+0.35 RMS weight) | 2 S1 + 2 S2 | 73.56% | 70.23% | 72.65% | 73.23% | 71.48% |
| Coasting oracle ±35 ms *(holds prediction on a miss)* | 2 S1 + 2 S2 | 53.69% | 42.13% | 52.49% | 52.06% | 52.99% |
| Coasting oracle ±100 ms | 2 S1 + 2 S2 | 87.02% | 86.60% | 85.07% | 84.77% | 86.58% |

### 3. Consumer PCG `inputs/` (105 human-annotated recordings, Difficulty 1–5 + Impossible)

*Note: Native's frame/S1 models were trained on a subset (~53 recordings) of `inputs/`, so native's in-corpus score is optimistic here; PhysioNet 2016 and CirCor held-out (Tables 1–2) are completely out-of-subject evaluations. The oracle rows depend only on ground-truth beat timing.*

| Method | Seeds? | Onset+Offset ±100 ms F1 | Center ±60 ms F1 | Center ±100 ms F1 | Diff 1 (18) | Diff 4 (27) | Diff 5 (10) | Impossible (6) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Native engine** | **No** | **99.53%** | **99.35%** | **99.53%** | 99.94% | 99.37% | 98.77% | 98.60% |
| `huo_faithful` (Table 2: ±25 + ±10 ms) | 2 S1 + 2 S2 | 40.68% | 26.34% | 40.91% | 43.14% | 36.77% | 36.29% | 37.81% |
| `huo_literal` | 2 S1 + 2 S2 | 38.78% | 23.01% | 38.81% | — | — | — | — |
| `steelman_150ms_energy` (+0.35 RMS weight) | 2 S1 + 2 S2 | 51.57% | 46.86% | 51.68% | 55.99% | 50.79% | 49.50% | 52.59% |
| Coasting oracle ±35 ms *(holds prediction on a miss)* | 2 S1 + 2 S2 | 49.17% | 37.99% | 49.18% | 49.02% | 47.64% | 44.31% | 36.26% |
| Coasting oracle ±100 ms | 2 S1 + 2 S2 | 80.74% | 80.68% | 80.68% | 87.30% | 76.44% | 74.72% | 76.82% |

## Why Huo 2026's Published Claims Were Not Reproduced

Our faithful replication reaches 48.65% (PhysioNet 2016) and 51.08% (CirCor) against the published 98.08% and 96.41%. This is a replication failure, not proof that the published numbers are impossible: the paper omits details that could matter (template length, Gaussian width, `T` update, polarity selection), and our tracker scores at the level of the coasting oracle, which suggests it loses lock and does not recover.

1. **Oracle bounds — coasting vs clamping:**
   `run_causal_oracle` in `benchmark.py` *coasts*: when no ground-truth event lies within the window it emits its own prediction and predicts the next beat from it, so errors accumulate as a random walk. That is a pessimistic policy, not an upper bound. A perfect detector limited to ±W would instead land on the window edge nearest the true event (*clamping*), cutting the error by W each beat and re-acquiring. Clamping oracles at ±35 ms (onset+offset ±100 ms; see *Fidelity audit*) reach **89.78% / 92.56%** on PhysioNet 2016 and **90.36% / 93.34%** on all CirCor (median-5 / last-RR `T`), and **75.76% / 78.97%** with fixed $T_0$. These remain below the published results but are not strict upper bounds either: they reuse the last locked event duration for onset/offset and use simple period predictors.

   The waveform-extremum oracle table below came from code that is not in the repository; its numbers sit in the range of the coasting oracle, so treat them as coasting-policy results, not ceilings:

   | Dataset | `\|ΔRR\| > 35 ms` | Fixed $T_0$ (±35 ms) | Last RR (±35 ms) | Med-5 (±35 ms) | CV-Kalman (±35 ms) | Global Med $T$ (±35 ms, non-causal) | Med-5 (±150 ms) | Med-5 (±250 ms) | Huo 2026 Claimed F1 |
   |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
   | `training-a` | 44% | 33.0% | 36.1% | 39.3% | 36.9% | 44.1% | 84.8% | 95.8% | *97.35% / 97.40%* |
   | `training-b` | 44% | 61.7% | 65.3% | 64.7% | 65.6% | 88.3% | 89.9% | 98.4% | *98.97% / 95.71%* |
   | `training-c` | 64% | 29.1% | 26.7% | 30.0% | 31.8% | 33.6% | 64.5% | 95.0% | *95.68% / 93.62%* |
   | `training-d` | 33% | 48.7% | 53.0% | 52.7% | 53.2% | 57.0% | 85.7% | 93.7% | *97.64% / 96.41%* |
   | `training-e` | 34% | 42.5% | 44.0% | 45.1% | 46.2% | 59.7% | 92.8% | 98.4% | *98.95% / 98.08%* |
   | `training-f` | 48% | 36.5% | 34.1% | 39.5% | 35.3% | 51.2% | 84.3% | 96.8% | *98.04% / 97.01%* |
   | `CirCor-200` | 35% | 53.6% | 52.0% | 53.5% | 54.9% | 65.2% | 91.8% | 98.7% | *96.41%* |

2. **Beat-to-beat interval variability (full 6,035 files):**
   **31.4%** of consecutive RR transitions in PhysioNet 2016 (**94.3%** of recordings) and **32.6%** in CirCor (**87.6%** of recordings) change by more than 35 ms. A beat outside ±35 ms degrades tracking but does not by itself end it: a detector that lands near the window edge re-acquires, as the clamping oracle shows. Where `training-c` changes exceed 100 ms in 30–45% of transitions (e.g. `c0001`, `c0012`), loss of lock is likely for any ±35 ms tracker.
3. **Table 7 ablations:**
   - Table 7 claims `w/o Kalman prediction` (fixed initial $T_0$) achieves **96.74% F1** on PhysioNet 2016 and **95.17%** on CirCor, above the **75.76%** and **78.97%** of a fixed-$T_0$ clamping oracle at ±35 ms. This makes the claim implausible but not proven impossible.
   - Table 7 claims `w/o MKS boundary refinement` (disabling a $\pm 7.5\text{ ms}$ boundary adjustment) reduces F1 by **5.15 percentage points** (`98.08% -> 92.93%`) and raises FP/1000 from 47 to 270 under a **$\pm 100\text{ ms}$** tolerance. MKS moves boundaries by at most ±7.5 ms and does not add or remove detections; our faithful ablation shows virtually zero difference (`48.65%` vs `48.80%`), as expected.
4. **Amplitude-blind normalized correlation (Eq. 30):**
   Dividing by $\|g_p\|_2$ makes confidence scale-invariant, so low-amplitude diastolic noise or 1-cycle waveform sidelobes ($\sim 33\text{ ms}$ on a 30 Hz S1) routinely exceed $\tau = 0.92$. Widening the search window to $\pm 150\text{ ms}$ without energy weighting barely helps (`58.15%` / `53.44%`), while adding RMS weighting jumps F1 by ~20 points (`75.86%` / `73.56%`) — yet still trails our native engine by >21 points, especially on S2 (`63.89%` vs `96.49%` on PhysioNet 2016) where independent tracking confuses louder S1s for S2.
5. **Not fully automatic and lacks cardiac-cycle structure:**
   Requiring 2 ground-truth S1s and 2 ground-truth S2s per recording is unusable in real-world automatic segmentation, and independent S1/S2 tracking cannot handle Lone S1 (vanishing S2 at high BPM), exercise/recovery HR ramps, or S1/S2 collision/phase-swap constraints.

## Fidelity audit: can a faithful tracker reach the published numbers?

Run: `python -m references.huo2026.benchmark --groups physionet circor circor_other --models huo_faithful huo_response_peak steelman_150ms_energy oracle_35ms oracle_35ms_clamp oracle_35ms_clamp_last oracle_35ms_clamp_fixed --output outputs/huo2026/scores_v2.csv`. Leading label fragments unusable as seeds (onset at the recording start or shorter than 40 ms, e.g. a 19 ms S2 at t = 0) are dropped for every model (`clean_labels`). Onset+offset ±100 ms F1:

| Method | Seeds? | PhysioNet 2016 | CirCor held-out | CirCor all |
|---|---:|---:|---:|---:|
| Native engine | No | 97.21% | 95.39% | 96.02% |
| Huo 2026 (published) | 2 S1 + 2 S2 | *98.08%* | — | *96.41%* |
| `huo_faithful` | 2 S1 + 2 S2 | 49.68% | 52.23% | 51.33% |
| `huo_response_peak` (MOSSE response-peak localisation, 60 ms template half-width) | 2 S1 + 2 S2 | 53.36% | 54.45% | 53.20% |
| `steelman_150ms_energy` | 2 S1 + 2 S2 | 76.27% | 73.58% | 72.94% |
| Coasting oracle ±35 ms | 2 S1 + 2 S2 | 48.08% | 53.72% | 52.63% |
| Clamping oracle ±35 ms, median-5 $T$ | 2 S1 + 2 S2 | 89.78% | 91.12% | 90.36% |
| Clamping oracle ±35 ms, last-RR $T$ | 2 S1 + 2 S2 | 92.56% | 93.48% | 93.34% |
| Clamping oracle ±35 ms, fixed $T_0$ | 2 S1 + 2 S2 | 75.76% | 79.68% | 78.97% |

Findings:

- **Failure mode is prediction, not detection.** On a PhysioNet subset, the true reference extremum lay outside ±35 ms of the prediction in ~72% of tracked beats. When it lay inside, the correlation filter landed within 20 ms ~83% of the time; with a perfect prior it lands within 20 ms ~82% of the time. Once outside the window, the detector picks a point inside it, the period estimate follows its own predictions, and the tracker does not re-acquire (e.g. `a0127` S1 keeps $T pprox 1.02$ s while true RR falls to ~0.85 s).
- **Paper-unspecified settings do not close the gap.** Subset sweeps of Gaussian width (5/10/20 ms), template half-width (40/60 ms), filter regularisation, period mode (`med5`/`last`) and response-peak localisation moved F1 by about ±3 points (≈ 45–55%). Response-peak localisation helps only while the truth is under half an oscillation cycle beyond the window; further out it locks onto sidelobes.
- **The paper's window is not wider than ours.** Fig. 6 plots candidates for $j = -25{:}1{:}25$ samples (≈ ±12.5 ms at 2 kHz), narrower than Table 2's ±25 ms used here.
- **Widening the window is not enough.** ±150 ms plus amplitude weighting reaches 76% / 73%; independent S1/S2 trackers then confuse the two sounds.
- **Conclusion.** With the stated design, a correlation-filter tracker reaches about half the published F1, and an idealised detector that always moves toward the truth reaches ~90–93%. The published 98.08% / 96.41% (and Table 7's 96.74% / 95.17% with fixed $T_0$) were not reproduced and would need tracking behaviour the paper does not describe. This does not prove the numbers were fabricated: undisclosed implementation details could exist.
