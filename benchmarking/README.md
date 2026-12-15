# Native evaluation

Run commands from the repository root. Start with
`python benchmarking/run_benchmark.py inputs/ -j 1` to score recordings with
annotation sidecars. [Dataset adapters](adapters/) prepare audio and reference
labels. [Shared scoring](bench_scoring.py) matches predicted beats to references.

| Study | Scripts | Reports |
| --- | --- | --- |
| CirCor | `circor_fp_audit.py`, `circor_phase_audit.py` | [Optimization](../docs/benchmarks/circor-optimization.md), [phase decoding](../docs/benchmarks/global-phase-decoding.md) |
| Regression checks | `state_invariants.py`, `compare_fixes.py`, `analyze_severity.py` | [PCG library results](pcg_library_results.md) |

See [training](../training/README.md) for model fitting and [research](../research/README.md) for detector experiments and results.

The [Springer comparisons](../references/README.md) use these same scoring
helpers. The heart-rate comparison moved to
[compare_hr_band.py](../references/springer2015/compare_hr_band.py).

## Dataset locations

Set `PCG_DATASETS` before starting a benchmark, training session, study or
Springer comparison. It points to the directory containing the public datasets.
The default is `../cardiology-research-library/Datasets/PCG` relative to the
repository. A dataset path supplied on the command line takes precedence.

```powershell
$env:PCG_DATASETS = "D:/Datasets/PCG"
python benchmarking/adapters/circor.py --n 10
```

| Dataset | Directory under `PCG_DATASETS` |
| --- | --- |
| CirCor | `circor-digiscope-1.0.3/training_data` |
| PhysioNet Challenge 2016 | `physionet-challenge-2016` |
| PASCAL | `pascal-chs-2011` |
| Auricle | `auricle-1.0.1` |
| EPHNOGRAM and SensSmartTech | `physionet-ephnogram` and `senssmarttech` |

See [datasets.py](datasets.py) for path resolution. The native benchmark still
reads annotated recordings from `inputs/`. `PCG_LIBRARY` controls saved analyses.

## Checking structural regressions

Run `python benchmarking/state_invariants.py` on the same recordings as the
baseline. The gate checks file count only, so a matching count cannot confirm
recording identity. It fails if any defect total or the number of failed
analyses increases. See the [metric definitions](../tools/README.md).

For a separate corpus, give it its own baseline. For example, from PowerShell
run these commands before and after a change respectively.

```powershell
python benchmarking/state_invariants.py inputs --baseline "$env:TEMP/pcg-before.json" --write-baseline
python benchmarking/state_invariants.py inputs --baseline "$env:TEMP/pcg-before.json"
```

[Parameter overrides](params.py) use comma-separated `key=value` pairs.
Set `STATE_PARAM_OVERRIDES` for the structural gate or `BENCH_PARAM_OVERRIDES`
for the annotated benchmark and CirCor runs.
