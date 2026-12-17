# Detector experiments

> **Local annotation quality.** The annotator checked only S1. S2 timings in
> the local manual recordings are inaccurate. Treat manual S2 scores and
> S1/S2 swap counts as exploratory. Use CirCor for S2 timing comparisons.

Run study modules from the repository root with `python -m research.<module>`.
The reports include commands, data requirements and result tables. Some
experiments depend on cached predictions from earlier training runs. The
[training extra](../training/README.md) covers model fitting. Configure the
[dataset root](../benchmarking/README.md#dataset-locations) before running studies.

Compare variants within the same study. Manual annotations changed between
the [local S1 study](reports/local-s1.md), [Pass 3 checks](reports/pass3-ablation.md)
and [short-cycle study](reports/short-cycles.md). Their production scores can
differ even when the detector makes identical predictions.

| Study | Modules | Results |
| --- | --- | --- |
| S1 detection | `cache_s1_study`, `verify_s1_study`, `ablate_s1`, `fit_ablation`, `summarize_s1_study` | [S1 ablations](reports/s1-ablation.md), [Pass 3](reports/pass3-ablation.md) |
| Local timing and frame evidence | `local_s1`, `local_s1_groups`, `frame_prior` | [Local evidence](reports/local-s1.md), [frame prior](reports/frame-prior.md) |
| Rhythm changes | `transition`, `short_cycles` | [Transitions](reports/transition.md), [short cycles](reports/short-cycles.md) |
| Unified classifier | `unified_check`, `unified_phase`, `unified_s2`, `unified_partial` | [S1](reports/unified-check.md), [phase](reports/unified-phase.md), [S2 placement](reports/unified-s2.md), [CirCor-only S2 training](reports/unified-partial.md) |
| Preprocessing and peak extraction | `front_end` | [Frozen-model tuning and full benchmark](reports/front-end.md) |
| Parameter sensitivity | `sensitivity`, `preliminary` | [Sensitivity, interactions and configuration benchmark](reports/sensitivity.md) |
| Shared parameters | `preliminary --previous-defaults` | [Shared defaults and replay](reports/shared-params.md) |
| Preliminary classifier | `preliminary` | [Pairing and lone S1 scoring](reports/preliminary.md) |
| Decoder simplification | `decoder_check` | [Exact timeline comparison](reports/decoder-check.md) |
| Simplified candidate scoring | `simple_scores` | [Removing the delay check](reports/simple-scores.md) |
| Individual S1 misses | `miss_audit` | [419 misses and production recovery](reports/miss-audit.md) |
| Frozen classifiers | `frozen`, `bench_states --frozen` | [Shared timing comparison](reports/frozen.md) |
| Time-varying timing uncertainty | `uncertainty`, `bench_states --varying` | [Beat-by-beat uncertainty](reports/varying.md) |
| Recording-specific timing uncertainty | `uncertainty`, `bench_states --uncertainty` | [Adaptive and fixed timing scales](reports/uncertainty.md) |
| Beat displacement | `rhythm`, `bench_states --displacement` | [Underlying rhythm and individual offsets](reports/displacement.md) |
| Probabilistic timing | `rhythm`, `bench_states --rhythm` | [Frozen CNN and cycle timing](reports/rhythm.md) |
| Acoustic embeddings | `embedded_states`, `bench_states --embedded` | [Matched temporal comparison](reports/embedded-states.md) |
| Temporal refinement | `temporal_states`, `bench_states --temporal` | [Long and short context](reports/temporal-states.md) |
| Direct state baseline | `state_baseline`, `bench_states` | [Frame network alone](reports/state-baseline.md) |
| Recording-specific adaptation | `unified_adapt` | [Acoustic profiles and controls](reports/unified-adapt.md) |
| Auricle | `auricle_compare`, `auricle_summary`, `auricle_diagnostics`, `auricle_motion` | [Dataset](reports/auricle.md), [comparison](reports/auricle-comparison.md) |

The [Pass 4 Viterbi prototype](viterbi.py) needs the [archived Pass 3 emissions](../docs/archive/pass3%20archived%20logic.md).
The production pipeline ends at Pass 3. The [decoder tests](../tests/test_viterbi.py)
exercise the prototype independently.
