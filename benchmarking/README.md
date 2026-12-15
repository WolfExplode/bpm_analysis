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
