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
spectra with the recording's median S1 and S2 spectra. It also estimates the typical
S1-to-S2 delay from complete cycles and checks for S2 near that delay. It skips this
timing check when the 90th percentile of beat intervals exceeds 1.25 times the 10th.
Together these adjustments can change a candidate's score by at most ±1.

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
