# Native benchmarks and experiments

Run commands from the repository root. Start with
`python benchmarking/run_benchmark.py inputs/ -j 1` to score recordings with
annotation sidecars. [Dataset adapters](adapters/) prepare audio and reference
labels. [Shared scoring](bench_scoring.py) matches predicted beats to references.

| Study | Scripts | Reports |
| --- | --- | --- |
| CirCor | `circor_fp_audit.py`, `circor_phase_audit.py`, `train_phase_model.py` | [Optimization](../docs/benchmarks/circor-optimization.md), [phase decoding](../docs/benchmarks/global-phase-decoding.md) |
| Auricle | `auricle_compare.py`, `auricle_summary.py`, `auricle_diagnostics.py`, `auricle_motion.py` | [Dataset](../docs/benchmarks/auricle.md), [comparison](../docs/benchmarks/auricle-comparison.md) |
| Frame evidence | `ephnogram_frames.py`, `train_frame_model.py`, `frame_prior.py` | [EPHNOGRAM](../docs/benchmarks/ephnogram-training.md), [frame prior](../docs/benchmarks/frame-prior.md) |
| S1 detection | `train_s1_classifier.py`, `cache_s1_study.py`, `verify_s1_study.py`, `ablate_s1.py`, `fit_ablation.py`, `summarize_s1_study.py` | [Ablations and training overlap](../docs/benchmarks/s1-ablation.md) |
| Alternative S1 features and timing | `local_s1.py`, `local_s1_groups.py`, `short_cycles.py`, `transition.py` | [Local evidence](../docs/benchmarks/local-s1.md), [short cycles](../docs/benchmarks/short-cycles.md), [transitions](../docs/benchmarks/transition.md) |
| Regression checks | `state_invariants.py`, `compare_fixes.py`, `analyze_severity.py` | [PCG library results](pcg_library_results.md) |

The [Springer comparisons](../references/README.md) use these same scoring
helpers. The heart-rate comparison moved to
[compare_hr_band.py](../references/springer2015/compare_hr_band.py).
