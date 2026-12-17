# Native heart sound detection

Pass 1 selects anchor beats and estimates BPM over time. Pass 2 uses that
curve to evaluate candidate pairs and Lone S1 beats. Its trained models
refine the candidates before Pass 3 builds and corrects the state timeline.
The [engine defaults](../pcg/engine/config.py) control all three passes.

## Where Pass 2 makes decisions

1. The heuristic classifier proposes S1s and S1/S2 pairs. Timing and prominence
   each adjust pair confidence using the same signed multiplier rule. Their
   expected values and thresholds remain separate.
2. With the learned classifier enabled, `score_s1_candidates` computes one score
   per candidate. It measures frame evidence once for the final candidate list
   and shares it across the S1 trees, direct frame adjustment and phase trees.
   The [frame prior experiment](../research/frame_prior.py) uses this same function
   for its native scores.
3. `_decode_cycles` chooses a sequence from those scores. A high score alone
   does not guarantee selection. `refine_s1_candidates` then assigns observed
   S2s inside the selected cycles. If there are too few candidates or the
   decoder selects fewer than two S1s, the heuristic decisions stand.

## Where to start tuning

The first block in [config.py](../pcg/engine/config.py), `TUNING_PARAMS`,
groups 17 controls by what you observe. The [sensitivity study](../research/reports/sensitivity.md)
records the effect of changing each one. Start with one change at a time.

| Observation | Check first |
|---|---|
| Raw peaks merge or split | Envelope smoothing and minimum peak spacing |
| Too many small peaks or missing quiet ones | Peak prominence quantile |
| Peaks consistently fall off center | Peak refinement window and sound maximum |
| Too few anchor pairs or too many lone S1s | Pass 1 pairing threshold, then pairing and lone S1 thresholds |
| S2 consistently early or late | Expected duration at 60 BPM and its slope |
| Repairs spread outside noisy sections | Gate amplitude, merge gap and padding |

Edit the source block for a persistent default. For an experiment, pass
a full copy such as `dict(DEFAULT_PARAMS, envelope_smooth_window_ms=35)`.
The dictionaries are combined at load time. Editing the tuning dictionary
in memory later will leave the merged defaults unchanged. `FALLBACK_PARAMS`
affect phase decisions only when the learned classifier did not assign phase.
The full settings and engine changes can mark older saved analyses stale.

## Candidate extraction defaults

The dynamic height floor uses the 30th percentile of local envelope troughs
(`noise_floor_quantile`). This is separate from the prominence needed for
raw peaks. For S1s missing from the envelope candidates, the frozen frame
model now needs a probability of at least 0.36 to propose an additional
candidate (`s1_frame_candidate_threshold`). The phase classifier and decoder
still evaluate that candidate. See the [paired benchmark](../research/reports/front-end.md)
for the tradeoffs and earlier values.

## Shared tuning controls

Start with a fresh copy of [DEFAULT_PARAMS](../pcg/engine/config.py).
These nine settings replace twenty separate defaults. The
[benchmark](../research/reports/shared-params.md) checks the unchanged defaults.

| Control | Default | Effect |
|---|---:|---|
| `lone_s1_rhythm_share` | 0.65 | Sets the rhythm weight. Amplitude gets 1 minus this share. |
| `stability_strength` | 0.30 | Sets the pairing multiplier range from 0.70 to 1.30. Zero removes this adjustment outside recovery. |
| `use_pair_history` | True | Enables recent-pair estimates for both timing and prominence. Each keeps its own history length. |
| `s1_min_prominence_ratio` | 0.40 | Applies the same prominence threshold to paired and lone S1s. |
| `sound_min_sec` | 0.030 | Minimum duration of either sound. |
| `sound_nominal_sec` | 0.080 | Nominal duration of either sound. |
| `sound_max_sec` | 0.120 | Maximum duration of either sound and width of both edge search windows. |
| `phase_duration_clamp_min_sec` | 0.02 | Discard shorter systole and diastole values before smoothing. |
| `phase_duration_clamp_max_sec` | 3.0 | Discard longer systole and diastole values before smoothing. |

Keep the share and strength in [0, 1]. Use `param(params, key)` to read an
old per-use name. Direct indexing into new defaults requires the names
above. Explicit old values take precedence for their own use, so editing
a shared control in a full old settings dictionary can leave old values
in effect. Existing analyses can be flagged as stale by the workspace
because both the saved key set and engine code changed.

## Tuning preliminary S1 decisions

Both passes use [the same scoring functions](../pcg/engine/confidence_engine.py).
`pairing_intervals` computes the expected beat interval and the minimum,
nominal and maximum S1-to-S2 intervals. The remaining timing values are
computed only when a caller requests the full state durations.

- `_rhythm_fit` maps fractional beat interval error to confidence for
  paired, lone, missed and forward beats. Pairing allows 5% deviation
  before applying the curve. `pairing_rr_penalty_max` sets the penalty scale.
- Lone S1 amplitude is the ratio of current to previous strength above
  the noise floor, capped at one. `lone_s1_rhythm_share` controls the mix.
  Amplitude receives the remainder.
- The pair forward check still examines the third peak in the proposal
  window. At default settings the lower prominence bound is 35% of S2
  and the drop threshold is 40%. See the [comparison](../research/reports/preliminary.md).

## Tuning beat continuity

In [`_decode_cycles`](../pcg/engine/sound_classifier.py), `min_rr` sets the
minimum beat spacing (180 ms). Gaps longer than `restart_gap` (1.6 s)
let the decoder start fresh without a penalty. Within a segment, the first
interval is free of change penalties. For each later interval the decoder
compares its log duration with the previous one. The first `tolerance`
(0.07) of absolute change is free, then the cost increases at `slope`
(4 points per unit) up to `max_cost` (2.5 points). Each selected beat
earns its candidate score plus one point. See the
[decoder comparison](../research/reports/decoder-check.md).

## S1 classification

The native detector refines S1 candidates using a bundled gradient-boosted classifier
trained on 53 recordings with manual state sequences. It compares each peak's
envelope shape and timing with sounds one and two cycles away. A sequence decoder
combines those scores with changes in beat interval to select S1 peaks, and can
restart after a gap. Setting the engine parameter
`enable_s1_classifier` to false selects the previous timing-based phase logic.
The trainer reserves whole recordings within each difficulty level before fitting.
The frame and S1 weights were trained with scikit-learn 1.8.0 and PyTorch 2.11.

## Frame evidence

The classifier also reads a frame model: a small convolutional network that labels
every 10 ms of the band-passed audio as S1, S2 or neither from its 25–295 Hz
spectrum. It adds how each candidate sounds to the envelope and rhythm evidence, and
its S1 and S2 probabilities appear as traces in the workspace. The engine runs it with
NumPy (`pcg/engine/frame_model.npz`); training needs PyTorch. Follow the [training setup](../training/README.md) first. The commands below overwrite the production weights.
```bash
python -m training.train_frame_model inputs --steps 4000 --ephnogram "PATH_TO_EPHNOGRAM"
python -m training.train_s1_classifier inputs --frame-oof outputs/frame_model/oof.npz
```
The first command never trains on the classifier's reserved recordings. It splits the
rest into folds by uploader or series, so the out-of-fold probabilities the classifier
is trained on come from a model that never heard that source. Retrain both together:
without the frame model file the frame features are missing and the trees send them
down an untrained default branch.

`--ephnogram` adds half of each training batch from
[EPHNOGRAM](https://physionet.org/content/ephnogram/) exercise and rest recordings. They are
labelled from the simultaneous ECG
([training/ephnogram_frames.py](../training/ephnogram_frames.py)), using only windows
whose PCG is noted Good and whose ECG timing is physiological. See
[EPHNOGRAM training](benchmarks/ephnogram-training.md). On a GPU the frame trainer
takes about two minutes, and the classifier trainer about thirty seconds.

The sequence decoder also reads the frame model directly. It adds the model's S1 log
odds, capped at ±1, to each candidate's classifier score (`s1_frame_evidence_weight`,
`s1_frame_evidence_clip`), and adds a candidate where the model finds an S1 that has no
envelope peak (`s1_frame_candidate_threshold`). See
[frame-evidence decoding](benchmarks/frame-evidence-decoding.md). Pass 3 reports large gaps as overlays. Synthetic gap insertion was removed after it increased false detections ([Pass 3 ablation](../research/reports/pass3-ablation.md)).

## Recording-specific evidence and phase scores

With at least five confident examples of each sound, the decoder compares candidate
spectra with the recording's median S1 and S2 spectra. This adjustment is bounded
by ±1. At the default settings, the frame odds and the spectral comparison each
contribute at most one point before the phase blend. The sequence decoder handles
beat spacing. The [scoring comparison](../research/reports/simple-scores.md)
explains why we removed the separate S1-to-S2 delay check.

A second tree ensemble compares the attack, centre and decay of neighbouring sounds
across three frequency bands, plus the timing of alternating candidates. It contributes
up to 75% of the combined score when the first classifier is uncertain. Pass 3 keeps
the observed timeline when high-frequency noise flags overlap at least a quarter of
eight or more S1s. This guard applies only when the learned classifier ran.

## Training and evaluation

Run `python -m training.train_phase_model` to reproduce `pcg/engine/phase_model.npz`
from CirCor. See the [phase discrimination benchmark](benchmarks/phase-discrimination.md)
for the training split, ablation and remaining failure cases. See the
[35-configuration S1 study](../research/reports/s1-ablation.md) for comparisons of
the individual passes, single-model alternatives and the verified implementation cleanup.
The [unified classifier follow-up](../research/reports/local-s1.md) evaluates local timing
and acoustic templates on exercise, irregular rhythms and tempo changes.
The [single-classifier benchmark](../research/reports/unified-check.md) compares
the current engine with three alternatives on manual S1 and S2 labels, public
recordings and exercise data.
The [phase benchmark](../research/reports/unified-phase.md) repeats the comparison
after the withdrawal of one annotation and measures S1/S2 swaps directly.
