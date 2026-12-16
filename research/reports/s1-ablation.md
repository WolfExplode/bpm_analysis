# Which S1 detection stages earn their place?

The 35 configurations below used earlier manual annotations. The later
[short-cycle study](short-cycles.md) tests a different simplified detector
and breaks down errors during tempo changes and irregular rhythms.

We compared 35 configurations on the same 3,945 recordings with 158,017 acoustic S1
references. The [full results](s1-ablation.csv) include both tolerances, every group,
misses, extras, possible phase flips and counts of improved and regressed recordings.

**Keep the detection decisions for now.** The best single classifier lowered the
pooled error count by 257, but it missed 138 more S1s overall. On the manual set it
added 89 misses and 49 extras. Because those recordings are a priority, we kept the
original model weights and simplified the implementation. None of the tested
model substitutions improved both the manual and pooled F1.

## What changed in the engine

* The two heuristic passes now share the detected, refined peaks and prominence
  details. Beat history, classification and debugging state remain separate.
* Removed the unused amplitude-deviation series, redundant trough list, and obsolete
  large-gap classification branch and raw-peak override. The internal diagnostic
  field deviation_series is gone. Saved configurations containing
  deviation_smoothing_factor may produce a stale-key warning.
* Both learned classifiers now traverse trees in batches of up to 512 candidates.
  They accumulate the bias and tree outputs in the original order.

We reran the complete pipeline after the cleanup. Every file matched the original
per-file TP, FN, FP and possible flip counts at both tolerances. The baseline also
matched earlier full-pipeline S1 counts at 100 ms. On a separate sequential timing
sample, all state boundaries matched exactly. The 65 files took 14.60 s before and
13.01 s after, a 10.9% reduction. The 60 short public files took 7.59 → 6.15 s,
while five longer manual files took 7.01 → 6.85 s. This was one paired timing run,
with a warm-up file excluded. Wall time varies with machine load.

## Follow-up simplification

We ran the default pipeline on the same 3,945 recordings before and after
simplifying the pairing logic, using commit `72acc03` as the baseline.
Every file matched on final S1 sample indices, S1/S2 pairs, state names and
boundary samples, the Pass 1 curve, Pass 2 belief BPM, Pass 3 BPM prior, BPM
summary and peak and recovery times. This preserves the S1 scores below.
The comparison excludes tooltip text and boundary metadata.

* A weak middle peak changes which S2 candidate is tried first. The old
  interval-specific lookahead was a subset of the prominence rule and could
  retry an identical rejected pair. Each candidate is now evaluated at most once.
* Accepted pairs are recorded directly for stability scoring and downstream
  output. The detector no longer reconstructs them from debug labels.
* The timing and prominence ratio scores share one piecewise linear calculation
  with separate parameters. Both measured phase durations use the same routine.
* Pass 2 samples the Pass 1 BPM curve once at all candidate times. Internal
  callers of `PeakClassifier` now supply the curve as `pass1_bpm` instead of
  the former `pass1_bpm_prior` callback. The public analysis entry point is unchanged.

## Pass 1 and Pass 2 simplification, 2026-12-14

We compared the default pipeline at `bb5d6ac` with the simplified classifier
on the same 3,945 recordings. For each pass we compared raw peak indices,
accepted S1 indices and each candidate's label and three label scores. All
7,890 pass results matched. Final S1 samples, S1/S2 pairs, state names and
boundary samples, BPM summaries and curves, peak and recovery times, gap
overlays and measured phase curves also matched. The comparison excludes
diagnostic wording.

Both versions scored 99.701% manual S1 micro-F1 at ±100 ms and 99.653% at
±60 ms, using the live annotations from the [Pass 3 comparison](pass3-ablation.md).
The corresponding pooled scores were 98.302% and 97.812%. The historical
ablation table below uses earlier manual annotations. We used exact agreement
of predictions as the acceptance criterion so uncertain labels could not
favor either version.

* Pair scoring now returns confidence directly. A counter tracks consecutive
  rejected peaks and resets on an accepted pair or lone S1. Neither calculation
  reads the diagnostic records.
* Each candidate uses one set of BPM intervals. Timing and S1/S2 prominence
  use one bounded pair history with separate window lengths. Paired and lone
  S1s share the prominence penalty calculation with their original thresholds.
* The unused `contractility_expected_history_min` and
  `s1_s2_expected_history_min` settings were removed. Both calculations
  still start when half their configured window is available, rounded down
  with a minimum of one pair. Older settings files may produce stale-key warnings.

## Shared candidate scoring, 2026-12-15

We compared the default engine at `22ce062` with the shared scoring implementation
on all 106 WAV files with matching manual annotation files in `inputs`. The engine
ran on audio alone. We compared predictions directly, without rescoring annotations.
All files matched exactly on final S1 samples, S1/S2 pairs, state names and boundary
samples, final peak labels and label scores, the Pass 1 BPM curve, BPM summary and
metrics. This check excludes tooltip text and boundary metadata. Timing and
prominence traces now use the same signed adjustment format.

The decoder still receives all three uses of frame evidence. Computing the candidate
features once removes repeated measurement without changing their weights. This
comparison does not measure speed or establish the benefit of any individual model.

## Accuracy tradeoffs

S1 micro-F1 in percent at ±100 ms. Group F is included in PhysioNet.

| Configuration | Manual | CirCor | PhysioNet | Group F | Pooled |
|---|---:|---:|---:|---:|---:|
| Current detector | 99.468 | 96.259 | 97.938 | 86.668 | 98.220 |
| Skip Pass 1 | 99.460 | 96.212 | 97.944 | 86.661 | 98.215 |
| Skip S2 timing support | 99.468 | 96.259 | 97.936 | 86.655 | 98.219 |
| Single model with heuristic seeds | 99.310 | 96.647 | 98.027 | 87.454 | 98.254 |
| Single model without heuristic seeds | 99.267 | 96.676 | 98.029 | 88.130 | 98.243 |
| Single model with recording context and no heuristic seeds | 99.345 | 96.756 | 98.062 | 87.823 | 98.299 |

* **Pass 1** made a small contribution to S1 detection. Removing it added 9 manual
  errors and 16 on CirCor, while saving 10 on PhysioNet. It also produces the
  recovery estimate and the initial BPM curve. We did not assess those outputs.
* **S2 timing support** had the smallest effect. Removing it improved five files,
  worsened seven, and added two errors in total. That small difference alone does
  not establish a reliable benefit. The existing function stays for exact parity.
* **CNN and decoder** had large effects. Removing the frame pathway added 78,611
  errors. Removing the sequence constraint added 3,640. These interventions measure
  dependence in the existing detector. The remaining models were not retrained to
  compensate for missing CNN features.
* **Noise repair** saved 47 manual errors but added 20 in group F. Removing its
  frequent-overlap safeguard added 192 in group F. Blanket removal would lose
  useful repairs on long recordings.
* **Single model** variants replace both tree ensembles and their hand-weighted
  blend, retaining the CNN, candidate generator, sequence decoder and timeline.
  The best pooled variant had 395 fewer extras and 138 more misses. Its ±60 ms
  pooled F1 was 97.806%, up from 97.730%. The comparison covers S1 only. Changes
  to S2 placement can change the possible-flip count independently of S1 quality.

## Design and limitations

The evaluation contains 105 manual files, 862 CirCor recordings from subjects absent
from the phase training sample, 2,873 PhysioNet 2016 hand-corrected recordings,
20 PASCAL A and 85 PASCAL B files. See [reference conventions](../../benchmarking/pcg_library_results.md).
Manual matches are one-to-one, with unmatched predictions in unannotated or noisy
regions ignored and every missed beat counted separately. Public predictions are
clipped to labeled spans where available. A missed S1 near a predicted S2 is also
reported as a possible flip. Pooled scores weight beats, so long recordings and large
cohorts contribute more. ECG-only proxies were excluded.

Single-model experiments fit the same 1,000 CirCor training recordings as the
phase model and 53 manual recordings with archived out-of-fold CNN predictions.
The 105-file manual cohort includes training material and similar recordings.
On the remaining 52 files, the first seeded single model still dropped from
99.066% to 98.878%. These are development comparisons. We did not measure S2
accuracy, BPM accuracy, or clinical outcomes. No winner was selected for deployment
on the basis of the pooled score alone.

## CSV key

* **no_prior** runs just the second heuristic pass using the original hint.
  **anchors** uses only first-pass labels. **raw** removes both sets of heuristic seeds.
  **no_pairs** removes S2 pairs after S1 selection.
* **no_frame** removes all CNN-dependent paths. **no_extra** drops CNN-only peak
  proposals. **no_boost** drops direct log odds. **no_templates**, **no_timing** and
  **no_adapt** remove spectral adaptation, delay evidence and both, respectively.
* **no_phase** removes the supplemental classifier. **fixed_mix** fixes its weight at
  50%. **no_decode** thresholds scores at −1, retaining the decoder's unit intercept.
  **no_repair** and **no_guard** remove noise repair and its safeguard separately.
* **no_adjust**, **raw_adjust** and **anchors_adjust** remove both direct log odds
  and adaptation from the indicated original models. **trees_only** keeps the
  original S1 trees alone. **phase_only** and **raw_phase** use the phase trees alone
  with and without heuristic seeds. CNN proposals remain enabled.
* **linear**, **contrast** and **vote** replace the direct boost with 2P(S1)−1,
  P(S1)−P(S2), and the sign of P(S1)−0.5. The **_simple** suffix drops timing support.
  **naive_simple** is no_prior without timing.
* **unified**, **naive_unified** and **independent** use one 200-tree model with
  ordinary, second-pass-only and absent seeds. The first two use the same weights.
  The **_adjust** suffix on these new models restores direct log odds and adaptation.
  **context** and **independent_context** use 350 trees with recording-level
  probability summaries and recording evidence as features, with and without seeds.

## Reproduction

Run from the repository root with the PCG library in the adjacent research repository,
the same inputs and the original outputs/frame_model/oof.npz archive. Use a fresh
outputs/s1_study directory when changing datasets. Only the study scripts use the
experimental weights. The cached arrays contain recording-derived data and stay local.

    python -m research.cache_s1_study
    python -m research.fit_ablation
    python -m research.fit_ablation --context
    python -m research.ablate_s1 outputs/main.jsonl
    python -m research.ablate_s1 outputs/models.jsonl --variants baseline unified naive_unified independent unified_adjust independent_adjust naive_simple context independent_context
    python -m research.ablate_s1 outputs/direct.jsonl --variants baseline linear linear_simple contrast contrast_simple vote_simple
    python -m research.verify_s1_study > outputs/final.jsonl
    python -m research.summarize_s1_study outputs/main.jsonl outputs/models.jsonl outputs/direct.jsonl --verify outputs/final.jsonl > outputs/s1-ablation.csv

The replay caches preprocessing, alternative seed sequences and CNN outputs. It
recomputes the selected S1s, S2 pairing and final state timeline, reusing identical
decisions within a recording. Display-only gap diagnostics are skipped in replay.
The verification command runs the unmodified public entry point with diagnostics enabled.
