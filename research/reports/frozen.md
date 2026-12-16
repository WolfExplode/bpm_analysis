# Frozen classifiers with a shared probabilistic decoder

Keep production for the local recordings. Adding phase helped on CirCor.
The full experiment had fewer public S1 errors than production at both
tolerances, but missed substantially more S1s locally.

## Results

Each entry is misses plus extras at ±60 ms / ±100 ms. A misplaced event
can count twice. The [aggregate CSV](frozen.csv) uses baseline, varying,
s1 and phase in column order. Each experimental column retains the CNN.

| Evaluation | Production | CNN alone | + S1 | + S1 and phase |
|---|---:|---:|---:|---:|
| Local S1 outside training (54) | 300 / 254 | 577 / 483 | 533 / 465 | 596 / 522 |
| Irregular windows | 68 / 66 | 154 / 130 | 139 / 117 | 136 / 118 |
| Tempo changes | 56 / 50 | 93 / 87 | 86 / 80 | 87 / 83 |
| Public S1 (3,840) | 6,522 / 5,028 | 6,973 / 5,159 | 6,597 / 5,083 | 6,422 / 4,894 |
| PhysioNet S1 | 4,607 / 3,469 | 4,419 / 3,069 | 4,109 / 2,983 | 4,117 / 2,981 |
| CirCor S1 (862) | 1,610 / 1,266 | 2,251 / 1,793 | 2,184 / 1,802 | 2,000 / 1,616 |
| CirCor S2 | 2,345 / 1,809 | 2,298 / 1,894 | 2,257 / 1,879 | 2,070 / 1,692 |

CirCor phase swaps at ±100 ms were 914, 1,341, 1,332 and 1,188 in column
order. Only circor_phase uses flip for swaps among mutually nearest
matches. Public includes PhysioNet, CirCor and PASCAL. Local difficulty
windows overlap.

## Where the differences came from

At ±100 ms the S1 classifier prevented 21 local extras while adding
three misses versus CNN alone. Phase then added 54 misses and three
extras. The full experiment had 419 misses and 103 extras versus 159
and 95 in production. Six files improved, 28 worsened and 20 tied.
The paired 95% interval for the 268 additional errors was +111 to +457.

On public S1, the full experiment prevented 281 extras while adding
147 misses versus production. It improved 389 recordings, worsened 287
and tied 3,164. PhysioNet accounted for 488 fewer errors, offset by 350
more on CirCor and four more on PASCAL.

Adding phase to S1 reduced CirCor S1 errors by 186 (51 subjects improved,
18 worsened) and S2 errors by 187 (62 improved, 13 worsened). Paired 95%
intervals were −284 to −106 and −277 to −112. The full model's 117 fewer
S2 errors versus production had a wider interval of −340 to +88.
Intervals use 10,000 paired resamples of local recordings or 288 CirCor
subjects with seed 42. These are reused development sets.

## Design and limits

[Experiment](../frozen.py) predictions(inputs) uses the original frozen
frame CNN probabilities. The first pass, time-varying displacement costs
and [decoder](varying.md) are shared. Each experimental path optimizes
its own final trajectory with exactly the same cost array.

The two enhanced paths use production envelope candidates, additional
CNN candidates and preliminary S1 picks. The first adds the frozen S1
tree ensemble. The second uses production's confidence-weighted phase
blend on those scores, which can give phase zero weight. Both trees
already use timing information. Preliminary picks can also reflect
production heuristics and available BPM hints.

To map a candidate score onto frames, multiply the CNN S1 odds by the
exponential of the nearest peak's log odds weighted by a Gaussian with
40 ms standard deviation. Renormalization preserves the S2 to background
ratio. This mapping is an experimental choice. The classifiers share
CNN evidence, so the combined odds may be overconfident. The experimental
paths omit production's separate frame bonus, recording template bonus,
cycle selection, pairing and Pass 3 corrections. Differences from
production cannot be attributed to the timing model alone.

All weights were unchanged. Production and CNN-only scores matched prior
runs per recording, and both CirCor S1 evaluation paths agreed. Local
scoring used checked S1 only on 107 live files excluding DJI 02. The
original CNN historically used unchecked local S2 timings. CirCor alone
provided S2 and swap evaluation.

## Reproduce

Use the [time-varying study](varying.md) caches and per-file results.
The benchmark writes per-record counts to outputs/frozen.

~~~powershell
$env:OMP_NUM_THREADS = "4"
$env:OPENBLAS_NUM_THREADS = "1"
python -X utf8 -m research.bench_states manual --frozen --workers 9
python -X utf8 -m research.bench_states circor --frozen --workers 7
python -X utf8 -m research.bench_states public --frozen --workers 7
python -X utf8 -m research.bench_states report --frozen
~~~
