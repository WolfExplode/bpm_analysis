# Simplifying candidate scoring

Removed the recording-wide S1-to-S2 delay check. This retires a second
timing decision inside acoustic scoring, including its tempo gate, delay
window, spread estimate and support threshold. The recording adjustment
now only compares spectra. The candidate decoder still scores changes
in beat spacing. Frozen weights, preliminary picks, pairing, phase blend
and final correction are unchanged.

## Results

Each cell shows misses plus extras at ±60 / ±100 ms, except the last
row which counts direct phase swaps. CirCor is included in public S1.
Only checked S1 annotations are used locally.

| Evaluation | Previous | Simplified | Frame only | Linear + spectra | Linear alone |
|---|---:|---:|---:|---:|---:|
| Local S1 outside training (54) | 300 / 254 | 300 / 254 | 334 / 280 | 318 / 270 | 330 / 280 |
| Public S1 (3,840) | 6,522 / 5,028 | 6,520 / 5,030 | 6,573 / 5,087 | 6,504 / 5,014 | 6,774 / 5,266 |
| CirCor S1 (862) | 1,610 / 1,266 | 1,608 / 1,266 | 1,626 / 1,284 | 1,604 / 1,264 | 1,686 / 1,336 |
| CirCor S2 | 2,345 / 1,809 | 2,348 / 1,810 | 2,362 / 1,824 | 2,330 / 1,806 | 2,433 / 1,889 |
| CirCor swaps | 873 / 914 | 874 / 914 | 882 / 927 | 869 / 911 | 930 / 972 |

All 54 local S1 timelines matched exactly. This preserves 292 recoveries
from the [419 misses](miss-audit.md), with 159 total misses and 95 extras
at ±100 ms. Public S1 improved on five recordings and worsened on seven
at that tolerance, with five more misses and three fewer extras overall.
One CirCor recording gained an S2 miss. These repeatedly evaluated
recordings guide development. They cannot establish equivalence on new audio.

## What to tune

In [score_s1_candidates](../../pcg/engine/sound_classifier.py) the frame
log odds and spectral similarity each contribute up to one point by
default, before the phase blend. Keep the clipped log odds. Replacing
them with a linear probability score reduced public errors but added
19 local extras for three fewer misses at ±100 ms. Keep spectral similarity
too. Removing it increased both local and public errors.

The [CSV](simple-scores.csv) uses legacy, baseline, frame, linear and
direct in table order. Frame only omits the recording adjustment. Linear
uses 2P(S1) - 1 plus spectral similarity. Linear alone doubles that frame
term to preserve the two-point range. All variants retain both tree models.

## Reproduction

Use the S1 study cache, live labels, frozen benchmark CSVs and original
miss audit traces. Run from the repository root.

```powershell
python -m research.simple_scores manual
python -m research.simple_scores circor
python -m research.simple_scores public
python -m research.simple_scores report
```

The report checks the previous algorithm against the frozen benchmark
per recording, group and tolerance. The production rerun also matched
the pre-change simulation for every count across all five configurations.
Older studies that compare against saved production results need matching
baseline versions across stages. The previous delay calculation lives
in research/legacy_delay.py for replay only.
