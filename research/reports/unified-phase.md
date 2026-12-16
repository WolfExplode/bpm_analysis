# Learning S1 and S2 discrimination without new decision rules

> **Local annotation quality.** The annotator checked only S1. S2 timings in
> the local manual recordings are inaccurate. Treat manual S2 scores and
> S1/S2 swap counts as exploratory. Use CirCor for S2 timing comparisons.

**Keep production.** Emphasizing confusing examples during training reduced
phase swaps on CirCor but increased them on the manual recordings. The earlier
local-similarity model had the best manual S1 results. Its improvement over
the previous unified model was only three manual swaps and it lost 57 swaps
on CirCor. None of the new fits improved both sets over the previous unified
classifier.

## Direct phase comparison

The manual benchmark used all 107 active recordings. The withdrawn DJI 02
recording was absent from both the live list and the 53 training recordings.
Its old cached copy was ignored. The direct manual comparison below uses the
other 54 recordings outside training, with 33,564 S1 and 33,539 S2 references.
CirCor has 862 labeled evaluation recordings from 288 subjects.

Each cell counts swaps at **±60 ms / ±100 ms**. Lower is better. Match each
reference sound to the nearest predicted sound regardless of label, retaining
only mutual nearest neighbors within tolerance. Count opposite labels among
these matches. A reversed S1/S2 pair can contribute two swapped sounds. A
missed sound alone cannot contribute a swap.

| Classifier | Manual | CirCor |
|---|---:|---:|
| Production (baseline) | 123 / 130 | 873 / 914 |
| Previous unified (low) | 102 / 109 | 744 / 777 |
| Extra frame context (context) | 109 / 116 | 769 / 811 |
| Acoustic training only (acoustic) | 108 / 115 | 772 / 807 |
| Acoustic with context (acoustic_context) | 116 / 123 | 753 / 796 |
| S1, S2 and other (three) | 123 / 133 | 759 / 799 |
| Mild reweighting (mild) | 102 / 110 | 722 / 757 |
| Strong reweighting (hard) | 106 / 118 | 679 / 714 |
| Earlier local similarity (local_low) | 101 / 106 | 799 / 834 |

At ±100 ms, strong reweighting reduced swaps for 29 CirCor subjects and
increased them for 10 versus low. The change was −63 swaps (paired 95%
bootstrap interval −120 to −14). Manual swaps rose by nine (−10 to +29).
Local similarity improved six manual files and hurt three, a change of −3
(−15 to +10). Its CirCor change was +57 (+15 to +109). Intervals resample
whole manual recordings or CirCor subjects 10,000 times with seed 42. These
are repeated development comparisons without adjustment for model selection
or retraining variability.

## Detection tradeoffs

A model could reduce swaps by missing sounds. These are separate one-to-one
detection errors (misses plus extras) at ±100 ms, except the F1 row.

| Evaluation | Production | Previous unified | Strong weights | Local similarity |
|---|---:|---:|---:|---:|
| All manual S1 | 393 | 267 | 285 | 257 |
| Outside training S1 | 254 | 226 | 242 | 212 |
| Outside training S2 | 473 | 532 | 551 | 526 |
| Irregular S1 windows outside training | 66 | 96 | 105 | 87 |
| Tempo change S1 windows outside training | 50 | 62 | 67 | 56 |
| Public S1, 3,840 recordings | 5,028 | 4,327 | 4,398 | 4,265 |
| Auricle exercise S1 proxy F1 | 73.88% | 81.38% | 81.55% | 81.16% |

At ±60 ms on the 54 outside recordings, production had 731 S2
disagreements versus 1,350 for low and 1,338 for local similarity.
These counts cannot establish which model placed S2 more accurately.

[Full counts](unified-phase.csv) include both tolerances. Only the phase
group uses direct swaps in the flip column. Other groups use the previous
proxy (a missed reference near an opposite prediction). For direct phase
matching, a wrong label contributes one missed and one extra detection.
Manual direct matches use all predicted centers, so their extra count
can include predictions outside labeled windows. Use the separate S1 and
S2 rows for windowed detection errors. [CirCor direct counts](unified-phase-circor.csv)
restrict predictions to labeled windows.

## Training and controls

The [previous benchmark](unified-check.md) describes the decoder, S2
assignment and data sources. Both new sweeps ran production from audio on the
live manual set, replayed public cached inputs and used saved Auricle production
predictions. Production counts agreed per file, group and tolerance. No decoder,
pairing or correction rules changed. All unified variants use the same timing
support. Auricle has ECG proxies, so no direct phase results are inferred there.

- The acoustic training rows were aligned to the original 53 out-of-fold manual
  and 1,000 CirCor files. The S1 target vector matched exactly. The nearest
  candidate within the original 90 ms training tolerance received the S2 target
  unless already labeled S1. Counts were 48,374 S1, 45,207 S2 and 13,307 other.
- Context adds mean S1 and S2 probabilities in twelve consecutive 100 ms
  bins centered around the candidate. Three uses one multiclass fit with
  those features. The decoder receives S1 log odds against both other classes
  combined. Compare it with acoustic_context to isolate the target change.
  These acoustic-only models avoid assigning S2 labels from ECG.
- Mild and hard retain all 182 original inputs. For each labeled sound the
  sample weight is 1 plus the opposite frame probability multiplied by 1
  or 4 respectively. Other examples keep their weights. This adds no
  inference operations. Like low, context and local_low, these variants use
  exercise examples weighted 0.01 and five participant-separated Auricle folds.
  Local_low reuses the [existing local-similarity weights](noise-weights.md).

## Reproduce

Use the noise-weight caches and the original training annotations. Research
weights and per-recording results stay under outputs/unified_phase.

~~~powershell
$env:OMP_NUM_THREADS = "3"
$env:OPENBLAS_NUM_THREADS = "1"
python -X utf8 -m research.unified_phase train --workers 3
foreach ($stage in "manual", "public", "auricle") {
    python -X utf8 -m research.unified_phase $stage --workers 6
    python -X utf8 -m research.unified_phase $stage --weighted --workers 6
}
python -X utf8 -m research.unified_phase circor --workers 6
python -X utf8 -m research.unified_phase report
~~~
