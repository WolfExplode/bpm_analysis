# Shared tuning controls

The [configuration](../../pcg/engine/config.py) now has 111 algorithm
defaults, down from 122. Including the unchanged model and diagnostic
settings gives 127 defaults, down from 138. Twenty old settings resolve
from [nine controls](../../docs/native-engine.md#shared-tuning-controls).
Explicit legacy overrides remain available for replay. The count refers
to independent defaults exposed for routine tuning.

## Comparison with the preliminary classifier

Each cell shows misses plus extras at ±60 / ±100 ms. The final row counts
direct phase swaps. CirCor is included in public S1.

| Evaluation | Previous | Shared defaults |
|---|---:|---:|
| Local S1 outside training (54) | 300 / 254 | 300 / 254 |
| Irregular windows | 68 / 66 | 68 / 66 |
| Tempo changes | 56 / 50 | 56 / 50 |
| Public S1 (3,840) | 6,520 / 5,030 | 6,520 / 5,030 |
| CirCor S1 (862) | 1,608 / 1,266 | 1,608 / 1,266 |
| CirCor S2 | 2,348 / 1,810 | 2,348 / 1,810 |
| CirCor phase swaps | 874 / 914 | 874 / 914 |

All 138 previous values resolved identically. The [aggregate CSV](shared-params.csv)
uses baseline and simplified. Both preliminary passes matched the original
anchor and pair arrays on all 107 active local and 3,840 public recordings.
Every final S1 and S2 center matched. Local S2 labels were excluded from
accuracy scoring. These results cover the default operating point.
Changing a shared setting now changes multiple decisions together.

## Reproduction

Use the [preliminary study](preliminary.md) inputs and the default dictionary
saved before consolidation. The original defaults also match the three
literal parameter dictionaries in pcg/engine/config.py at 4469fdb.
The replay checks the resolved defaults, runs the new preliminary classifier
from audio, and compares against the original cached seeds. Both paths use
the same cached acoustic evidence, with the previous and new settings
respectively for downstream classification and correction. The script also
checks both sets of per-record counts against the preceding decoder study.

```powershell
python -m research.preliminary --previous-defaults outputs/params_before.json
```
