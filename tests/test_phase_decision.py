"""
Tests for the evidence-anchored phase decision (phase_decision.py).

Covers the timing lens, the gap-distribution context, the grammar-constrained
decoder, and a fidelity check that timing-only decoding reproduces the legacy
`_phase_subset_dp` chain exactly (so wiring it in changes only the substrate and
ordering, never the decoder maths).
"""
import random

from pcg.engine.phase_decision import (
    PhaseContext,
    TimingLens,
    build_context,
    decode_phase,
    decide_phase,
)


def _phase_subset_dp(
    centers: list[float],
    sys0: float,
    dia0: float,
    cycle: float,
    skip_pen: float,
    win: int = 6,
) -> list[tuple[int, str]]:
    """Pick the lowest-cost alternating S1/S2 chain through sound `centers`.

    Each chosen consecutive pair pays |Δt − expected|/expected for its interval
    (S1→S2 expects systole, S2→S1 diastole, same-state a full cycle = a skipped
    beat). Sounds left off the chain are charged `skip_pen` each (spurious/noise).
    O(n·win) dynamic program. Returns [(sound_index, "S1"/"S2"), …] in order.
    """
    n = len(centers)
    if n < 4:
        return []
    INF = 1e18

    def tcost(a: int, b: int, dt: float) -> float:
        if a == 0 and b == 1:
            return abs(dt - sys0) / sys0 if sys0 > 0 else INF
        if a == 1 and b == 0:
            return abs(dt - dia0) / dia0 if dia0 > 0 else INF
        return 1.0 + (abs(dt - cycle) / cycle if cycle > 0 else 0.0)

    dp = [[0.0, 0.0] for _ in range(n)]
    back: list[list[tuple[int, int]]] = [[(-1, -1), (-1, -1)] for _ in range(n)]
    for i in range(n):
        for s in (0, 1):
            best = skip_pen * i  # start the chain here: skip all earlier sounds
            bj = (-1, -1)
            for j in range(max(0, i - win), i):
                dt = centers[i] - centers[j]
                skipped = i - j - 1
                for sj in (0, 1):
                    c = dp[j][sj] + tcost(sj, s, dt) + skip_pen * skipped
                    if c < best:
                        best = c
                        bj = (j, sj)
            dp[i][s] = best
            back[i][s] = bj
    # Pick the cheapest endpoint, charging skips for sounds after it too.
    ei, es, bc = 0, 0, INF
    for i in range(n):
        for s in (0, 1):
            c = dp[i][s] + skip_pen * (n - 1 - i)
            if c < bc:
                bc = c
                ei, es = i, s
    out: list[tuple[int, str]] = []
    i, s = ei, es
    while i >= 0:
        out.append((i, "S1" if s == 0 else "S2"))
        i, s = back[i][s]
    out.reverse()
    return out


def _ctx(sys0=60.0, dia0=240.0, bpm=120.0, ceiling=200.0):
    return PhaseContext(sample_rate=600.0, sys0=sys0, dia0=dia0, cycle=sys0 + dia0,
                        bpm_est=bpm, bpm_ceiling=ceiling)


def test_timing_lens_scores_gap_spans_only():
    lens = TimingLens()
    ctx = _ctx()
    # systole span of exactly sys0 is perfect (score 0); off by sys0 scores -1.
    assert lens.score_span("systole", 0, 60, ctx) == 0.0
    assert lens.score_span("systole", 0, 120, ctx) == -1.0
    assert lens.score_span("diastole", 0, 240, ctx) == 0.0
    # abstains on sound spans
    assert lens.score_span("S1", 0, 60, ctx) == 0.0
    assert lens.score_span("S2", 0, 60, ctx) == 0.0


def test_timing_lens_inactive_above_ceiling():
    lens = TimingLens()
    assert lens.active(_ctx(bpm=120.0, ceiling=200.0)) is True
    assert lens.active(_ctx(bpm=260.0, ceiling=200.0)) is False


def test_build_context_learns_priors_from_gaps():
    centers = [0, 60, 300, 360, 600, 660, 900]  # short/long alternating gaps
    ctx = build_context(centers, sample_rate=600.0, bpm_ceiling=200.0)
    assert ctx is not None
    assert ctx.sys0 == 60.0 and ctx.dia0 == 240.0
    assert abs(ctx.bpm_est - 120.0) < 1e-6
    assert build_context([0, 60, 300], 600.0, 200.0) is None  # too few sounds


def test_decoder_recovers_alternating_phase():
    centers = [0, 60, 300, 360, 600, 660, 900]
    chain = decide_phase(centers, sample_rate=600.0, bpm_ceiling=200.0, skip_penalty=2.0)
    assert chain == [(0, "S1"), (1, "S2"), (2, "S1"), (3, "S2"),
                     (4, "S1"), (5, "S2"), (6, "S1")]


def test_no_decision_when_lens_inactive():
    centers = [0, 60, 300, 360, 600, 660, 900]
    # ceiling below the recording's bpm -> timing lens inactive -> no decision.
    assert decide_phase(centers, 600.0, bpm_ceiling=50.0, skip_penalty=2.0) == []
    # too few sounds
    assert decide_phase([0, 60, 300], 600.0, 200.0, 2.0) == []


def test_timing_only_matches_legacy_decoder():
    # Fidelity: with only an active TimingLens and no emission lens, the decoder is
    # the negation of the legacy cost DP, so the chosen chain must be identical.
    rng = random.Random(1234)
    for _ in range(40):
        n = rng.randint(4, 14)
        t = 0.0
        centers = []
        for _k in range(n):
            centers.append(t)
            t += rng.choice([55, 65, 235, 245]) + rng.uniform(-8, 8)
        ctx = build_context(centers, sample_rate=600.0, bpm_ceiling=10_000.0)
        if ctx is None:
            continue
        skip_pen = 2.0
        new = decode_phase(centers, ctx, [TimingLens(1.0)], skip_pen)
        old = _phase_subset_dp(centers, ctx.sys0, ctx.dia0, ctx.cycle, skip_pen)
        assert new == old
