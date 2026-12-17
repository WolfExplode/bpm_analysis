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

Run from the repository root. See [dataset locations](../benchmarking/README.md#dataset-locations) for the shared defaults.

```sh
python -m pip install -e ".[dev,springer]"
python -m pytest references/springer2015
python references/springer2015/compare_circor.py --help
python references/springer2015/compare_hr_band.py --help
```

The committed NPZ files are enough for inference. Pass the dataset location
with `--root` for comparisons. The original MATLAB release is local only, under
`springer2015/Logistic Regression-HSMM-based Heart Sound Segmentation/`.
Conversion and training scripts can overwrite model files.

## Huo 2026

The [Python implementation](huo2026/huo_tracker/) reproduces the online
prediction–detection–update temporal tracker from Huo et al. (2026),
*Biomed. Phys. Eng. Express* 12 055038. See the [algorithm notes and verification audit](huo2026/notes.md).

| Task | Entry point in `huo2026/` |
| --- | --- |
| Build cached ground-truth + native timelines | `python -m references.huo2026.datasets --public --inputs` |
| Run paired PhysioNet 2016 + CirCor benchmark | `python -m references.huo2026.benchmark --groups physionet circor circor_other` |
| Run paired consumer `inputs/` benchmark | `python -m references.huo2026.benchmark --inputs` |
| Run module unit tests | `python -m pytest references/huo2026/test_huo_modules.py` |

Requires only core dependencies (`numpy`, `scipy`, `soundfile`).

For native evaluation, see the [benchmark guide](../benchmarking/README.md).
