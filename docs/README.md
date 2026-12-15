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

- [CirCor optimization log](benchmarks/circor-optimization.md)
- [Confidence-gated phase decoding](benchmarks/global-phase-decoding.md)
- [Pipeline performance measurements](benchmarks/performance.md)
