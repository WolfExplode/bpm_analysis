# Recording-specific adaptation of the unified classifier

**Keep production unchanged.** Full adaptation improved CirCor totals,
including phase discrimination, but more than doubled S1 errors on the
local holdout versus production. Similarity alone avoided most of that
regression without establishing an overall gain over unified.

## Benchmark at ±100 ms

Errors are misses plus extras. A displaced sound can count twice.
Swaps count opposite labels among mutually nearest matched sounds.
Lower is better. Public S1 includes CirCor and PhysioNet. Local rhythm
windows overlap and cover only recordings outside training.

| Evaluation | Production | Unified | Calibration | Full | Similarity | Phase only |
|---|---:|---:|---:|---:|---:|---:|
| Local S1 outside training (54) | 254 | 287 | 283 | 513 | 304 | 460 |
| Irregular windows | 66 | 96 | 98 | 135 | 108 | 126 |
| Tempo changes | 50 | 76 | 65 | 102 | 68 | 97 |
| Public S1 (3,840) | 5,028 | 4,862 | 4,970 | 5,440 | 4,866 | 5,268 |
| PhysioNet 2016 S1 | 3,469 | 3,564 | 3,678 | 4,210 | 3,590 | 4,015 |
| CirCor S1 (862) | 1,266 | 1,000 | 995 | 916 | 975 | 956 |
| CirCor S2 | 1,809 | 966 | 965 | 874 | 938 | 928 |
| CirCor swaps | 914 | 766 | 752 | 698 | 752 | 734 |

At ±60 ms, production / unified / full gave 300 / 353 / 573 local
holdout S1 errors, 6,522 / 6,368 / 6,972 public S1 errors and
2,345 / 1,144 / 1,076 CirCor S2 errors. The direction was consistent.

## What changed at ±100 ms

**Extra detections dominate the local regression.** Compared with unified,
full adaptation increased misses from 161 to 184 and extras from 126 to
329. Seven files improved, 20 worsened and 27 tied. Three files alone
accounted for 164 of the net 226 added errors. The paired 95% interval
for the change was +63 to +430. The public set showed 124 fewer misses
but 702 more extras. These counts do not identify which extras were noise.

Preserving background probability still produced 324 local extras.
Changing the S1/S2 split can change which beats the decoder selects.
Using similarity alone reduced extras to 101 but increased misses to 203.
Its net change versus unified was +17 (interval −76 to +117).

**CirCor gains were uneven.** Against unified, full adaptation changed
S1 errors by −84 (interval −203 to +7), S2 errors by −92 (−210 to +2)
and swaps by −68 (about −152 to −1). S1 improved for 21 subjects and
worsened for 24 out of 288. The larger gains versus production include
the preceding unified model's improvements.

## How adaptation works

The [unified model](unified-partial.md) produces background, S1 and S2
probabilities every 10 ms. A second pass builds six spectral profiles
from these predictions, one per class for the whole recording and one
per class for the surrounding ±6 seconds. The pass uses future audio,
so this is an offline experiment.

Each profile averages unit-length spectra smoothed over five frames.
The weight of each frame is its squared probability for the class.
The average has one unit of zero-valued prior weight to shrink weak
profiles. Excluding ±120 ms around the query limits self-matching.
No hard confidence cutoffs or new beat selection rules were added.

A 32-unit tanh network reads the three original probabilities plus
the dot product, profile norm and log of one plus total weight for each
profile. It learns an additive correction to the log probabilities.
Apply softmax once and pass the corrected frames through the existing
candidate generator, S1 classifier, decoder, S2 regressor and Pass 3.
No weights change during inference. Profiles are rebuilt for each file.

The network learned from 2,722,324 labeled frames using out-of-fold
first-pass predictions on 53 local and 1,000 CirCor training recordings.
Manual supervision distinguishes S1 from everything else. Only CirCor
supplies S2 labels. The local evaluation uses S1 only and excludes DJI 02.

## Controls and scope

- **Production** is the current detector. **Unified** is the frozen
  partial-label model, which already includes earlier spectral features.
  Comparing with unified isolates the additional refinement pass.
- **Calibration** uses the same training batches and initialization
  with all 18 profile inputs masked. **Full** uses all profile inputs.
- Two exploratory follow-ups use the same evaluation sets. **Similarity**
  trains with only the six dot products and original probabilities.
  **Phase only** uses the full model's conditional S1/S2 probabilities
  while preserving the first pass's background probability.
- Live local audio and cached public spectra follow the previous study.
  The report checks production and unified counts against that study
  per recording and cross-checks CirCor S1 through both evaluation paths.
  The [CSV](unified-adapt.csv) includes all groups and both tolerances.
  Only the circor_phase rows count direct swaps in the flip column.
  Other flip values count misses near opposite-class predictions.
- Paired 95% intervals resample local files or CirCor subjects 10,000
  times with seed 42. They exclude training variability and model selection.
  The follow-ups need independent validation.

## Reproduce

Use the preceding study's caches, out-of-fold predictions, models and
per-recording results. Run training with PyTorch and evaluation with
the research dependencies. Models and per-file results stay under
outputs/unified_adapt.

~~~powershell
$env:OMP_NUM_THREADS = "4"
$env:OPENBLAS_NUM_THREADS = "1"
foreach ($stage in "train", "circor", "manual", "public") {
    python -X utf8 -m research.unified_adapt $stage
    python -X utf8 -m research.unified_adapt $stage --followup
}
python -X utf8 -m research.unified_adapt report
~~~
