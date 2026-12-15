# Reference projects

The app, CLI and batch jobs all use [the native engine](../pcg/engine/).
This directory holds standalone comparisons. Changes here do not invalidate
saved analyses. The main test suite runs without these optional dependencies.

## Springer 2015

The [Python port](springer2015/springer_hsmm/) implements the logistic regression
HSMM. See the [algorithm notes](springer2015/notes.md) and
[model and dataset notes](springer2015/Documentation.md).

| Task | Entry point in `springer2015/` |
| --- | --- |
| Compare the native engine and Springer on CirCor | `compare_circor.py` |
| Compare by ECG heart-rate band on EPHNOGRAM or SensSmartTech | `compare_hr_band.py` |
| Score model variants and investigate errors | `bench_models.py`, `analyze_failures.py`, `diag_states.py` |
| Convert or reproduce the original weights | `port_pretrained_model.py`, `train_on_springer_original.py` |
| Retrain on a different dataset | `train_on_circor.py`, `train_on_physionet2016.py` |

Run these commands from the repository root in an environment with the
[development dependencies](../requirements-dev.txt).

```sh
python -m pip install -r references/springer2015/requirements.txt
python -m pytest references/springer2015
python references/springer2015/compare_circor.py --help
python references/springer2015/compare_hr_band.py --help
```

The committed NPZ files are enough for inference. Pass the dataset location
with `--root` for comparisons. The original MATLAB release is local only, under
`springer2015/Logistic Regression-HSMM-based Heart Sound Segmentation/`.
Conversion and training scripts can overwrite model files.

For native evaluation, see the [benchmark guide](../benchmarking/README.md).
