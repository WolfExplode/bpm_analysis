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
| [benchmarking](../benchmarking/README.md) | Dataset adapters, scoring, training, and benchmark runners |
| [debug_helpers](../debug_helpers/README.md) | Commands for inspecting individual recordings and auditing defects |
| [scripts](../scripts/) | Annotation migration, heart-rate reactivity analysis, and Directory Opus integration |
| [Examples](../Examples/) | Sample outputs from the earlier HTML report workflow |

## Design and algorithms

- [Domain glossary](../CONTEXT.md)
- [Workspace requirements](workspace-requirements.md) and [architecture decisions](adr/)
- [Springer segmentation notes](../references/springer2015/notes.md)
- [Historical algorithm and design notes](archive/)

## Benchmark reports

The [benchmark guide](../benchmarking/README.md) groups scripts and results by study.

- [CirCor optimization log](benchmarks/circor-optimization.md)
- [Confidence-gated phase decoding](benchmarks/global-phase-decoding.md)
- [Pipeline performance measurements](benchmarks/performance.md)
