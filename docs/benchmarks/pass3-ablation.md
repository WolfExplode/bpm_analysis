# Pass 3 rule ablation

Pass 3 rules were written before the S1 classifier and frame model chose the beats. Each
rule that can change the reported S1s was switched off in turn and scored on four
benchmarks with the EPHNOGRAM-trained models. The Pass 3 phase decision was not tested:
it already never runs while the S1 classifier is on.

| Rule switched off | Manual reserved errors | Manual trained errors | CirCor F1 60 ms | CirCor F1 100 ms | SensSmartTech errors | EPHNOGRAM F1 100 ms |
|---|---|---|---|---|---|---|
| none (all on) | 22 | 46 | 93.09% | 94.34% | 59 | 95.03% |
| gap state insert (`pass3_enable_gap_state_insert`) | **17** | **27** | **93.42%** | **94.60%** | **54** | 95.09% |
| HF-noise repair (`pass3_enable_noise_repair`) | 23 | 50 | 93.19% | 94.39% | 59 | 95.03% |
| large-gap peak labelling (`pass3_enable_peaks_labeling_in_large_gaps`) | 22 | 46 | 93.09% | 94.34% | 59 | 95.03% |
| noisy-region strip (`pass3_calculate_noisy_regions`) | 22 | 46 | 93.09% | 94.34% | 59 | 95.03% |
| gap calculation (`pass3_calculate_large_gaps`) | 22 | 46 | 93.09% | 94.34% | 59 | 95.03% |
| gap insert, noise repair and gap labelling | 18 | 31 | 93.60% | 94.70% | 54 | 95.09% |

The EPHNOGRAM column uses the shipped frame model, which was trained on those subjects.
It is useful only for comparing rules with each other.

## Decisions

- **Gap state insert is off.** It fills long single-state spans with beats spaced by the
  heart-rate prior. That recovers some real beats: manual misses go from 21 to 16, and
  CirCor gains 115 true positives at 60 ms. But it adds more false ones: manual extras go
  from 21 to 50, and CirCor gains 592 false positives. The classifier's decoder already
  leaves a gap empty when nothing there sounds like S1.
- **HF-noise repair stays on.** Without it, CirCor gains 0.1 points, but the manual corpus
  gets five more errors.
- **Large-gap peak labelling is removed.** With the classifier choosing beats, it never
  altered a reported S1. The two display switches also change no result.

After switching gap insert off, the manual corpus has 44 errors (17 reserved, 27 trained)
and 132 unscored S1s. The invariant gate passes.
