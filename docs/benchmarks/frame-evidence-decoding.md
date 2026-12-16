# Frame-model evidence in the S1 sequence decoder

This experiment used a frame model trained only on manual recordings.
See [EPHNOGRAM training](ephnogram-training.md) for the follow-up with exercise
data and [phase discrimination](phase-discrimination.md) for the later CirCor split.

The frame model (`pcg/engine/frame_model.py`) already fed the S1 classifier through
peak features. Scored alone on CirCor, with plain peak-picking, it beat the full engine:
F1 at 60 ms was 91.1% against 90.3%. The two fail on different recordings. On the
236 recordings where the engine scored below 0.5, the frame model averaged 0.48
against the engine's 0.21. The decoder now uses the frame model in two more ways:

- **Evidence.** Each candidate's classifier log odds gains the frame model's S1 log
  odds (maximum P(S1) within ±40 ms). The log odds are capped at ±1
  (`s1_frame_evidence_clip`) so the decoder's interval-change cost (up to 2.5) can
  still reject a confident but wrong frame score.
- **Candidates.** A frame-model S1 run (P(S1) ≥ `s1_frame_candidate_threshold`) with
  no envelope candidate within 40 ms adds one, at the envelope maximum within 30 ms.

## Results

Tuned on a 1,000-recording CirCor subset (seed 0), then checked on the rest of CirCor,
on two ECG-referenced datasets and on the manual corpus.

| Set | Before | After |
|---|---|---|
| CirCor, 2,162 recordings outside the tuning subset, F1 at 60 ms | 90.1% | 92.1% |
| CirCor, all 3,162, F1 at 60 ms / 100 ms | 90.3% / 91.7% | 92.2% / 93.6% |
| CirCor S1/S2 swaps at 60 ms (all) | 2,295 | 1,912 |
| EPHNOGRAM, 550 windows, F1 at 100 ms | 93.61% | 94.23% (+0.62, subject bootstrap 95% CI +0.28 to +0.97) |
| SensSmartTech, 324 windows, F1 at 100 ms | 99.60% | 99.56% |
| Manual corpus, 17 reserved recordings, errors | 23 | 23 |
| Manual corpus, 53 trained recordings, errors | 28 | 26 |

Manual-corpus counts use the unscored rule below.

## The cap is a trade-off

Without the cap, CirCor and EPHNOGRAM gain more, but one SensSmartTech subject (9)
breaks. At weight 1 with no cap, that subject went from 19 to 88 errors: the frame model
is confidently wrong there, and in one window the decoder accepted beats 0.59 s apart
against a 0.77 s rhythm.

| Cap | CirCor tuning F1 at 60 ms | SensSmartTech F1 at 100 ms | Subject 9 errors |
|---|---|---|---|
| no evidence, candidates only | 91.1% | 99.59% | 21 |
| 0.5 | 92.0% | 99.60% | 22 |
| **1 (shipped)** | **92.5%** | **99.56%** | **38** |
| 2 | 93.1% | 99.46% | 60 |
| none, weight 1 | 93.1% | 99.31% | 88 |

## Manual-corpus scoring

Of the 184 errors the benchmark reported before this change, 117 were predicted S1s
inside spans the Annotation marks noisy (about one minute of audio across 70 files),
and others fell in time no span covers. They have no ground truth, so
`run_benchmark.py` now reports them as `unscored_extra`. Counted this way, the engine
before this change had 51 errors: 23 on reserved recordings, 28 on trained ones.
