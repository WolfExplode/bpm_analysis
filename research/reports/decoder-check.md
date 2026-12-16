# Simplifying beat selection

The [previous algorithm](simple-scores.md) and simplified decoder returned
identical ordered S1 and S2 center arrays on all 107 active local recordings
and 3,840 public recordings. The 862 CirCor recordings are part of the public
set. Only local S1 labels were scored. Local S2 equality checks behavior
without treating those annotations as accurate.

| Errors at ±60 / ±100 ms | Previous | Simplified |
|---|---:|---:|
| Local S1 outside training (54) | 300 / 254 | 300 / 254 |
| Irregular windows | 68 / 66 | 68 / 66 |
| Tempo changes | 56 / 50 | 56 / 50 |
| Public S1 | 6,520 / 5,030 | 6,520 / 5,030 |
| CirCor S1 | 1,608 / 1,266 | 1,608 / 1,266 |
| CirCor S2 | 2,348 / 1,810 | 2,348 / 1,810 |
| CirCor phase swaps | 874 / 914 | 874 / 914 |

Errors count misses plus extras except in the swap row. The [CSV](decoder-check.csv)
lists the shared totals. Every per-record count matched the previous run.

## Changes

The S1 classifier shares the six candidate intervals across its feature
calculations and computes alternating level and seed medians once. Both copies
of those columns remain in the original order for the frozen trees.

The decoder uses a single table for new segments and continuations. A start
wins ties. A restart already carries the best earlier score and pays no
interval or change penalty. Linking to any candidate before the restart
boundary can only tie or lose, since these costs are nonnegative. This
removes a separate two-second limit. The strict restart boundary remains
1.6 seconds. See [tuning beat continuity](../../docs/native-engine.md#tuning-beat-continuity).

## Reproduction

Run `python -m research.decoder_check` with the previous scoring study's
cache, labels, per-record CSVs and the saved pre-change classifier. The
script replays candidate selection, pairing and final correction on identical
inputs. It compares centers exactly, then verifies all counts. It does not
retrain models or recompute the upstream audio features.

The local snapshot can be reconstructed from the repository root if needed.

```python
from pathlib import Path
from subprocess import check_output

source = check_output(["git", "show", "4469fdb:pcg/engine/sound_classifier.py"]).decode()
source = source.replace("from scipy.special import expit", "from scipy.special import expit, logit")
source = source.replace("np.log(s1 / (1 - s1))", "logit(s1)")
target = Path("outputs/decoder_check/before.py")
target.parent.mkdir(parents=True, exist_ok=True)
target.write_text(source, encoding="utf8")
```
