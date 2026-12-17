# Detector sensitivity and routine tuning

## Full benchmark against ffaea96

The [simplified configuration](../../pcg/engine/config.py) reproduced every
anchor, anchor pair, preliminary S1, preliminary pair, final S1 center and
final S2 center on all 3,947 recordings. No weights changed. The
[benchmark CSV](sensitivity-benchmark.csv) includes misses and extras separately.

Cells show misses plus extras at ±60 / ±100 ms, except for direct phase swaps.
The groups overlap. Public S1 includes CirCor.

| Evaluation | ffaea96 | Simplified |
|---|---:|---:|
| Local S1 outside training (54) | 300 / 254 | 300 / 254 |
| Irregular windows | 68 / 66 | 68 / 66 |
| Tempo changes | 56 / 50 | 56 / 50 |
| All active local S1 (107) | 465 / 393 | 465 / 393 |
| Public S1 (3,840) | 6,520 / 5,030 | 6,520 / 5,030 |
| CirCor S1 (862) | 1,608 / 1,266 | 1,608 / 1,266 |
| CirCor S2 | 2,348 / 1,810 | 2,348 / 1,810 |
| CirCor phase swaps | 874 / 914 | 874 / 914 |

The replay rebuilt preliminary decisions from audio, checked them against
cached seeds, then decoded both configurations with the same cached acoustic
evidence. It checked per-record scores against the previous decoder benchmark.
Manual S2 labels are unreliable and excluded from scoring. Local S2 center
equality checks only compare the two algorithms. These are development data
that have been evaluated repeatedly.

## What changed when tuning

Across 23,408 one-at-a-time trials (209 variations × 112 recordings),
**84 of 108 settings** changed a per-record miss or extra count at one or
both tolerances. Seven more changed predicted centers without changing
these counts. The other 17 had no observed effect on centers. These
categories use both tested directions where applicable.

The table gives signed changes in errors on the sample. Each cell shows
±60 / ±100 ms. The baseline counts were 140 / 126, 164 / 132 and 142 / 124
respectively. Negative deltas mean fewer errors.

| Change from default | Local S1 | Public S1 | CirCor S2 |
|---|---:|---:|---:|
| Bandpass low edge 30 → 24 Hz | +9 / −11 | −11 / −11 | −6 / −8 |
| Peak prominence quantile 0.50 → 0.40 | +16 / +12 | +7 / +5 | −12 / −10 |
| Peak spacing 100 → 120 ms | -7 / −7 | +7 / +7 | −18 / −18 |
| Reference S1–S2 duration 320 → 256 ms | +2 / +2 | +10 / +8 | +145 / +11 |

The lower band edge improved all three ±100 ms totals but worsened local
precision of placement at ±60 ms. A shorter expected interval affected
CirCor S2 especially strongly at the tighter tolerance. Disabling the
learned classifier alone added 4,681 local S1 errors at ±100 ms.

Zero observed effect is insufficient evidence for removal. Both tested
forward penalty strengths left centers unchanged here, yet
[removing the penalty](preliminary.md) changed predictions in the full
benchmark. The duration limit on hum removal also exceeds all sampled
recording lengths at both tested settings.

## Configuration changes

There are 108 algorithm defaults (previously 111), plus four model and
12 diagnostic settings. Seventeen algorithm settings now sit together in
`TUNING_PARAMS`. The other 91 include advanced controls, five reporting
settings and four controls for the heuristic fallback. The shortlist covers
candidate extraction, pairing, sound timing and noise repair. It is a guide
to which controls to try first. Some sensitive settings such as sample rate
also change the input to the frozen models and remain advanced.

Three old names remain readable through `param` and explicit overrides.

- `pass3_calculate_noisy_regions` has no active reader. The noise gate and
  `pass3_enable_noise_repair` control segmentation and repair.
- `max_diastole_nominal_frac` only sets the unused return field
  `diastole_max`. The helper still returns it for compatibility.
- `s1_s2_expected_weissler_ref_bpm` duplicated a degree of freedom. The
  duration curve needs a slope and the expected duration at 60 BPM.
  A legacy duration D at rate R converts to D + slope × (R − 60).
  This preserves the entire line before clipping.

## Study design

The [screen](../sensitivity.py) used seed 20261216 to sample 16 local files
outside training, 48 held-out CirCor files, 36 PhysioNet Challenge files and
12 PASCAL files. The live local list excludes the withdrawn DJI 02.
Each trial changed one of 104 algorithm settings or four model settings.
The other seven algorithm settings control cropping, garbage collection,
HRV and trace reporting. Twelve diagnostics only affect overlays or warnings.

Numeric values moved about 20% either way, rounding integer steps to at least
one. The [209 variations](sensitivity.csv) show exact values, including narrower
ranges for constrained parameters and 700/800 Hz for sample rate to keep the
290 Hz band edge below Nyquist. Booleans were toggled. Each trial reran both
preliminary passes, classification and correction, refreshing preprocessing
and acoustic evidence when affected. Files were paired with their own control.

- `seed` counts recordings with changes to raw peaks, preliminary S1s or pairs.
- `s1` and `s2` count recordings with any change in the final center arrays.
- The local S1, public S1 and CirCor S2 columns give changes in misses plus
  extras at each tolerance. Positive values mean more errors. Columns ending
  in `_abs` sum absolute changes in misses and extras separately within each
  recording, so improvements and regressions cannot cancel. These are count
  changes. Event replacements within the same recording can still go unnoticed.

The [fallback experiment](sensitivity-fallback.csv) compared each phase control
with its own classifier-off baseline using cached preliminary seeds. Switching
off phase relabeling changed S1 centers on 65 files and added 185 local S1
errors at ±100 ms. All four phase controls affected predictions in this mode.

## Interactions

The [joint tests](sensitivity-pairs.csv) varied four related pairs at both
levels of each setting. The control sample was identical to the individual screen.
Three examples illustrate why tuning to one score can be misleading.

- A 32 ms envelope window with 80 ms peak spacing removed nine local errors
  at ±100 ms and added eleven at ±60 ms.
- Lowering both pairing thresholds to 0.56 and 0.40 removed nine local S1
  errors at ±100 ms and added seven public S1 errors and twelve CirCor S2 errors.
- At 256 ms reference duration, increasing the slope from 1.008 to 1.512
  raised the excess CirCor S2 errors at ±60 ms from 49 to 379. At 384 ms
  the same slope change reduced the excess from 155 to 21. The two controls
  must be considered together.

These are selected interactions on a sample. A setting with zero measured
effect here may still matter on other recordings or at other values.
No trial was used to change a numerical default.

## Reproduction

Use the [preliminary study](preliminary.md) inputs and the decoder study's
per-record scores. Save the reference defaults from the trusted local
commit before running the studies. Per-record data stay under outputs.

```powershell
git show ffaea96:pcg/engine/config.py | Set-Content -Encoding utf8 outputs/sensitivity_before.py
python -c "import json,runpy; print(json.dumps(runpy.run_path('outputs/sensitivity_before.py')['DEFAULT_PARAMS']))" | Set-Content -Encoding utf8 outputs/sensitivity_before.json
python -m research.sensitivity outputs/sensitivity_before.json
python -m research.sensitivity outputs/sensitivity_before.json --fallback
python -m research.sensitivity outputs/sensitivity_before.json --pairs
python -m research.preliminary --previous-defaults outputs/sensitivity_before.json --output outputs/sensitivity-benchmark
```
