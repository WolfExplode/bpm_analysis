# Project guide

For installation, controls, and CLI commands, start with the [user guide](../README.md).

## Repository layout

| Directory | What lives here |
| --- | --- |
| [pcg](../pcg/) | Recording and annotation formats, the analysis library, batch processing, and CLI |
| [pcg/engine](../pcg/engine/) | Native heart-sound detection, model weights, and algorithm parameters |
| [pcg/app](../pcg/app/) | Qt desktop application and annotation workspace |
| [references](../references/README.md) | Springer HSMM implementation, models, and training scripts |
| [tests](../tests/README.md) | Application and engine tests |
| [benchmarking](../benchmarking/README.md) | Dataset adapters, scoring, and regression checks |
| [training](../training/README.md) | Rebuild the frame, S1 and phase models |
| [research](../research/README.md) | Experimental detectors, study scripts, reports and result tables |
| [tools](../tools/README.md) | Diagnostics, annotation migration, smartwatch analysis and Directory Opus integration |

## Design and algorithms

- [Native detector and model evidence](native-engine.md)
- [Domain glossary](../CONTEXT.md)
- [Workspace requirements](workspace-requirements.md) and [architecture decisions](adr/)
- [Springer segmentation notes](../references/springer2015/notes.md)
- [Historical algorithm and design notes](archive/)

## Benchmark reports

See the [benchmark guide](../benchmarking/README.md) for evaluation commands and the [research index](../research/README.md) for experimental results.

- [Frame evidence in the decoder](benchmarks/frame-evidence-decoding.md) and [EPHNOGRAM training](benchmarks/ephnogram-training.md)
- [Phase discrimination on held-out CirCor subjects](benchmarks/phase-discrimination.md)
- [Pass 3 simplification checks](../research/reports/pass3-ablation.md) and [short-cycle and irregular rhythm results](../research/reports/short-cycles.md)
- [Dataset coverage and exclusions](benchmarks/pcg-expansion.md)

The [early CirCor experiments](archive/circor-optimization.md), [global phase decoder](archive/global-phase-decoding.md)
and [early runtime measurements](archive/performance.md) document the older timing-based detector.
