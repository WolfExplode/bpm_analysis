"""Characterization tests for timeline construction and interpolation (Pass 3).

These lock current behavior of the deterministic geometry/interval/interp
helpers so the Pass-3 logic can be refactored or split into modules safely.
"""
import numpy as np
import pandas as pd
import pytest

from pcg.engine import correction as corr, pass3_curves


# --- interval utilities -----------------------------------------------------

def test_merge_sorted_intervals_merges_overlap_and_touch():
    assert corr._merge_sorted_intervals([(0, 5), (3, 8), (10, 12)]) == [(0, 8), (10, 12)]
    # touching at the boundary (a <= lb) merges
    assert corr._merge_sorted_intervals([(0, 5), (5, 8)]) == [(0, 8)]
    # unsorted input is sorted first
    assert corr._merge_sorted_intervals([(10, 12), (0, 5)]) == [(0, 5), (10, 12)]
    assert corr._merge_sorted_intervals([]) == []


def test_half_open_intervals_intersect():
    assert corr._half_open_intervals_intersect(0, 5, 4, 10)
    assert not corr._half_open_intervals_intersect(0, 5, 5, 10)   # touching != overlap
    assert not corr._half_open_intervals_intersect(0, 5, 6, 10)


def test_span_intersects_merged_noise():
    merged = [(100, 200), (400, 500)]
    assert corr._span_intersects_merged_noise(150, 160, merged, 1000)
    assert corr._span_intersects_merged_noise(190, 410, merged, 1000)
    assert not corr._span_intersects_merged_noise(210, 390, merged, 1000)


def test_noise_sample_intervals_seconds_to_samples():
    segs = [{"start": 1.0, "end": 2.0}, {"start": 3.0, "end": 3.5}]
    out = corr._noise_sample_intervals(segs, sample_rate=100, n_samples=1000)
    assert out == [(100, 200), (300, 350)]


def test_noise_sample_intervals_guards():
    assert corr._noise_sample_intervals(None, 100, 1000) == []
    assert corr._noise_sample_intervals([], 100, 1000) == []
    # bad/degenerate segments dropped
    assert corr._noise_sample_intervals([{"start": 2.0, "end": 1.0}], 100, 1000) == []
    assert corr._noise_sample_intervals(["notadict"], 100, 1000) == []


# --- interpolation ----------------------------------------------------------

def test_interp_piecewise_linear_basic_and_edges():
    t = np.array([0.0, 10.0])
    y = np.array([0.0, 100.0])
    assert pass3_curves._interp_piecewise_linear(5.0, t, y) == pytest.approx(50.0)
    assert pass3_curves._interp_piecewise_linear(-5.0, t, y) == pytest.approx(0.0)    # left clamp
    assert pass3_curves._interp_piecewise_linear(20.0, t, y) == pytest.approx(100.0)  # right clamp


def test_interp_piecewise_linear_guards():
    assert pass3_curves._interp_piecewise_linear(5.0, np.array([1.0]), np.array([1.0])) is None
    assert pass3_curves._interp_piecewise_linear(5.0, np.array([0.0, 1.0]), np.array([1.0])) is None
    assert pass3_curves._interp_piecewise_linear(5.0, None, None) is None


def test_bpm_at_time_accepts_tuple_dict_series():
    times = [0.0, 10.0]
    bpm = [60.0, 120.0]
    assert corr._bpm_at_time(5.0, (times, bpm), fallback_bpm=0) == pytest.approx(90.0)
    assert corr._bpm_at_time(5.0, {"times": times, "bpm": bpm}, fallback_bpm=0) == pytest.approx(90.0)
    series = pd.Series(bpm, index=times)
    assert corr._bpm_at_time(5.0, series, fallback_bpm=0) == pytest.approx(90.0)


def test_bpm_at_time_fallbacks():
    assert corr._bpm_at_time(5.0, None, fallback_bpm=77.0) == 77.0
    assert corr._bpm_at_time(5.0, ([0.0], [60.0]), fallback_bpm=77.0) == 77.0   # < 2 points
    assert corr._bpm_at_time(5.0, "garbage", fallback_bpm=77.0) == 77.0
    assert corr._bpm_at_time(5.0, pd.Series(dtype=float), fallback_bpm=77.0) == 77.0


def test_bpm_at_time_edge_extrapolation_constant():
    times, bpm = [0.0, 10.0], [60.0, 120.0]
    assert corr._bpm_at_time(-5.0, (times, bpm), 0) == pytest.approx(60.0)
    assert corr._bpm_at_time(99.0, (times, bpm), 0) == pytest.approx(120.0)


# --- boundary geometry ------------------------------------------------------

def test_resolve_boundary_overlap_splits_overlap_at_midpoint():
    s1s, s1e, s2s, s2e = corr._resolve_boundary_overlap(90, 111, 95, 116, s1_next=300)
    assert s1e <= s2s          # overlap resolved
    assert s2e <= 300


def test_resolve_boundary_overlap_clips_s2_to_next_cycle():
    _, _, _, s2e = corr._resolve_boundary_overlap(90, 100, 200, 350, s1_next=300)
    assert s2e == 300


def test_paint_state_boundaries_fixed_window_no_overlap():
    s1s, s1e, s2s, s2e = corr._paint_state_boundaries(
        s1=100, s2=200, s1_next=300, s1_half=10, s2_half=10, n_samples=1000,
        use_transient_detection=False,
    )
    assert (s1s, s1e, s2s, s2e) == (90, 111, 190, 211)


def test_paint_state_boundaries_resolves_close_peaks():
    s1s, s1e, s2s, s2e = corr._paint_state_boundaries(
        s1=100, s2=105, s1_next=300, s1_half=10, s2_half=10, n_samples=1000,
        use_transient_detection=False,
    )
    assert s1e <= s2s          # close peaks no longer overlap
    assert s1s >= 0 and s2e <= 1000


# --- state-boundary list transforms -----------------------------------------

def test_make_sequential_later_segment_wins_shared_samples():
    boundaries = [
        (45, 55, "S1", {}),
        (0, 10, "S1", {}),
        (10, 50, "diastole", {}),
        (30, 48, "S2", {}),
    ]
    out = corr._pass3_make_sequential(boundaries)
    assert [b[:3] for b in out] == [(0, 10, "S1"), (10, 30, "diastole"), (30, 45, "S2"), (45, 55, "S1")]


def test_make_sequential_sounds_win_over_gaps():
    # A diastole that starts inside an S1 resumes after it; one lying wholly inside a
    # sound (an S2 that ran into the next S1) vanishes instead of cutting the S1 short.
    boundaries = [
        (0, 40, "S2", {}),
        (30, 60, "S1", {}),
        (40, 50, "diastole", {}),
        (55, 90, "systole", {"k": 1}),
    ]
    out = corr._pass3_make_sequential(boundaries)
    assert out == [(0, 30, "S2", {}), (30, 60, "S1", {}), (60, 90, "systole", {"k": 1})]


def _beat(s1, length=100):
    """One beat starting at *s1*: S1 10, systole 30, S2 10, diastole rest (empty meta, as after the phase decision)."""
    return [(s1, s1 + 10, "S1", {}), (s1 + 10, s1 + 40, "systole", {}),
            (s1 + 40, s1 + 50, "S2", {}), (s1 + 50, s1 + length, "diastole", {})]


def _labels_for(boundaries, n):
    code = {"S1": corr.STATE_S1, "systole": corr.STATE_SYSTOLE, "S2": corr.STATE_S2, "diastole": corr.STATE_DIASTOLE}
    labels = np.full(n, corr.STATE_DIASTOLE, dtype=np.int8)
    for a, b, name, _m in boundaries:
        labels[a:b] = code[name]
    return labels


def test_clear_hf_noise_on_s1_drops_whole_beat_and_clears_exactly_it():
    bd = _beat(0) + _beat(100) + _beat(200)
    labels, out = corr._pass3_clear_states_in_hf_noise(_labels_for(bd, 300), bd, [(105, 108)], 300)
    assert [b[0] for b in out] == [0, 10, 40, 50, 200, 210, 240, 250]
    assert (labels[100:200] == corr.STATE_UNKNOWN).all()
    assert not (labels[:100] == corr.STATE_UNKNOWN).any() and not (labels[200:] == corr.STATE_UNKNOWN).any()


def test_clear_hf_noise_in_diastole_keeps_s1():
    bd = _beat(0) + _beat(100) + _beat(200)
    labels, out = corr._pass3_clear_states_in_hf_noise(_labels_for(bd, 300), bd, [(170, 180)], 300)
    assert [b[:3] for b in out if 100 <= b[0] < 200] == [(100, 110, "S1")]
    assert (labels[110:200] == corr.STATE_UNKNOWN).all() and (labels[100:110] == corr.STATE_S1).all()


def test_clear_hf_noise_ignores_last_beat_and_noise_at_file_start():
    bd = _beat(0) + _beat(100)
    labels0 = _labels_for(bd, 200)
    labels, out = corr._pass3_clear_states_in_hf_noise(labels0.copy(), bd, [(0, 5), (150, 160)], 200)
    assert out == bd and (labels == labels0).all()


def test_rebuild_after_clear_never_overlaps_kept_segments():
    from pcg.engine.config import DEFAULT_PARAMS
    from pcg.engine.defects.overlaps import find_overlapping_states
    bd = _beat(0, 300) + _beat(300, 300) + _beat(600, 300) + _beat(900, 300)
    labels, out = corr._pass3_clear_states_in_hf_noise(_labels_for(bd, 1200), bd, [(305, 308), (850, 860)], 1200)
    labels, out = corr._pass3_rebuild_unknown_runs(labels, out, 1200, None, 60.0, 300, dict(DEFAULT_PARAMS))
    assert not (labels == corr.STATE_UNKNOWN).any()
    assert find_overlapping_states(out) == []


@pytest.mark.parametrize("width", [290, 300, 307, 311, 589, 604])
def test_rebuild_fills_gap_without_sliver_s1(width):
    from pcg.engine.config import DEFAULT_PARAMS
    # A gap that is not a whole number of (rounded) cycles must not end in a sliver S1.
    n = 100 + width + 50
    labels = np.full(n, corr.STATE_DIASTOLE, dtype=np.int8)
    labels[100:100 + width] = corr.STATE_UNKNOWN
    labels, out = corr._pass3_rebuild_unknown_runs(labels, [], n, None, 60.0, 300, dict(DEFAULT_PARAMS))
    s1 = [b for b in out if b[2] == "S1"]
    assert s1 and min(b[1] - b[0] for b in s1) >= 5
    assert out[-1][2] == "diastole" and out[-1][1] == 100 + width


def test_decide_phase_rekeys_meta_to_the_decided_cycles(monkeypatch):
    from pcg.engine.config import DEFAULT_PARAMS
    # Pass 2 painted: S1@10 S2@40 | S1@100 S2@130 | S1@190 (meta keyed by Pass 2's beats).
    # The decision drops S1@100 as noise and calls S2@130 an S1.
    bd = [
        (5, 15, "S1", {"s1": 10, "reasoning": {"notes": []}}),
        (15, 35, "systole", {"s1": 10, "s2": 40}),
        (35, 45, "S2", {"s1": 10, "s2": 40, "reasoning": {"notes": []}}),
        (45, 95, "diastole", {"s1": 10, "s2": 40, "s1_next": 100}),
        (95, 105, "S1", {"s1": 100}),
        (105, 125, "systole", {"s1": 100, "s2": 130}),
        (125, 135, "S2", {"s1": 100, "s2": 130, "reasoning": {"notes": []}}),
        (135, 185, "diastole", {"s1": 100, "s2": 130, "s1_next": 190}),
        (185, 195, "S1", {"s1": 190}),
    ]
    monkeypatch.setattr(corr.phase_decision, "decide_phase",
                        lambda *a, **k: [(0, "S1"), (1, "S2"), (3, "S1"), (4, "S2")])
    _labels, out, n_changed = corr._pass3_decide_phase(
        np.zeros(200, dtype=np.int8), bd, 100, dict(DEFAULT_PARAMS))
    assert n_changed == 3
    got = [(a, b, name, {k: v for k, v in m.items() if k in ("s1", "s2", "s1_next")}) for a, b, name, m in out]
    assert got == [
        (5, 15, "S1", {"s1": 10}),
        (15, 35, "systole", {"s1": 10, "s2": 40}),
        (35, 45, "S2", {"s1": 10, "s2": 40}),
        (45, 125, "diastole", {"s1": 10, "s2": 40, "s1_next": 130}),
        (125, 135, "S1", {"s1": 130}),
        (135, 185, "systole", {"s1": 130, "s2": 190}),
        (185, 195, "S2", {"s1": 130, "s2": 190}),
    ]
    relabelled = out[4][3]["reasoning"]["notes"]
    assert relabelled == ["Phase decision relabelled S2 → S1."]


def test_gap_overlay_is_display_only():
    from pcg.engine.config import DEFAULT_PARAMS

    peaks = np.array([100, 400, 700, 1600, 1900, 2200])
    envelope = np.zeros(2500)
    envelope[100:2400:100] = 1

    def analyze(show_gaps):
        params = dict(DEFAULT_PARAMS, pass3_calculate_large_gaps=show_gaps)
        result, data = corr.run_pass3_correction(
            peaks.copy(), peaks.copy(), {"s1_classifier_applied": True}, envelope, 300, params,
        )
        np.testing.assert_array_equal(result, peaks)
        return data

    hidden, shown = analyze(False), analyze(True)
    assert "pass3_large_gap_windows_samples" not in hidden
    assert shown["pass3_large_gap_windows_samples"]
    assert 1000 in shown["pass3_gap_decision_peaks_sensitive"]
    assert shown["pass3_state_boundaries"] == hidden["pass3_state_boundaries"]
    np.testing.assert_array_equal(shown["pass3_state_labels"], hidden["pass3_state_labels"])


def test_raster_handles_insufficient_data_and_invalid_bpm():
    grid, values = pass3_curves.dense_raster([0], [60], 100, 100)
    assert not grid.size and not values.size
    grid, bpm = pass3_curves.dense_raster([], [], 100, 100, fallback_bpm=80)
    np.testing.assert_array_equal(bpm, np.full(21, 80))
    grid, bpm = pass3_curves.dense_raster([0, 0.1], [-10, 90], 15, 100, fallback_bpm=80)
    np.testing.assert_allclose(bpm, [80, 40, 90, 90])


def test_noise_repair_keeps_existing_s1_anchor_for_partial_cycle():
    from pcg.engine.config import DEFAULT_PARAMS

    labels = np.full(300, corr.STATE_UNKNOWN, dtype=np.int8)
    labels[:12] = corr.STATE_S1
    first = (0, 12, "S1", {"s1": 6})
    labels, states = corr._pass3_rebuild_unknown_runs(
        labels, [first], 300, None, 60.0, 300, dict(DEFAULT_PARAMS),
    )
    assert [name for _, _, name, _ in states] == ["S1", "systole", "S2", "diastole"]
    for lo, hi, name, meta in states[1:]:
        assert meta["s1"] == 6
        assert meta["rebuild_source"] == "noise_repair"
        assert (labels[lo:hi] == corr.STATE_LABELS_ENCODING[name]).all()
