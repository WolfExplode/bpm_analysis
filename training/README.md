# Model training

Normal analysis uses the three NPZ files in [pcg/engine](../pcg/engine/).
Run `python -m pip install -e ".[training]"` for scikit-learn and PyTorch.
The [dataset root](../benchmarking/README.md#dataset-locations) supplies the
default CirCor training data. Use `--root` for a different training directory.

Run from the repository root. These commands write the production weights by
default. Use `--output` with a different path to keep a candidate separate.

```sh
python -m training.train_frame_model inputs --steps 4000
python -m training.train_s1_classifier inputs --frame-oof outputs/frame_model/oof.npz
python -m training.train_phase_model --root PATH_TO_CIRCOR_TRAINING_DATA
```

The frame trainer produces out-of-fold predictions for the S1 classifier.
See the [EPHNOGRAM notes](../docs/benchmarks/ephnogram-training.md) to include
ECG-labelled windows with `--ephnogram`. The [phase model](../docs/benchmarks/phase-discrimination.md)
uses the same subject split as [CirCor evaluation](../benchmarking/adapters/circor.py).
