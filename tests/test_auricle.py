import numpy as np
import pytest

from benchmarking.adapters.auricle import quality_checks, reference_windows, signals
from benchmarking.auricle_summary import accepted, activity_masks, event_counts, session
from benchmarking.bench_scoring import score_file


def test_calibration_and_absent_activity(tmp_path):
    header = tmp_path / "test.hea"
    header.write_text("test 2 1000 2\n"
                      "test.dat 32 2(-10)/mV 32 0 0 0 0 ECG\n"
                      "test.dat 32 5(10)/mV 32 0 0 0 0 Digital_Stethoscope\n")
    np.array([[0, 5], [-2147483648, 10]], dtype="<i4").tofile(header.with_suffix(".dat"))
    pcg, ecg, codes = signals(header)
    np.testing.assert_equal(pcg, [-1, 0])
    np.testing.assert_equal(ecg, [5, np.nan])
    np.testing.assert_equal(codes, [9, 9])


def test_activity_edges_and_adjacent_rest():
    masks = activity_masks(80000, [[0, 9], [10000, 0], [20000, 3], [50000, 0], [56000, 1]])
    assert masks["pre_exercise"].sum() == 10000
    assert masks["onset"].sum() == masks["sustained"].sum() == 15000
    assert masks["recovery"].sum() == 6000
    assert masks["exercise"][20000] and not masks["exercise"][50000]
    assert not masks["recovery"][56000]


def test_qrs_agreement_and_flat_audio():
    t = np.arange(30000)
    ecg = np.exp(-((t % 800 - 400) / 12) ** 2)
    pcg = np.sin(t * 0.4)
    pcg[1000:2000] = 0
    flat, check = quality_checks(pcg, ecg)
    assert flat == [1]
    window, = reference_windows(pcg, ecg)
    assert accepted(window, check[0])
    assert not accepted(window, [t + 0.2 for t in check[0]])
    assert not accepted({"valid": False}, [])


@pytest.mark.parametrize("pred", [[], [1.02, 1.07, 3.02]])
def test_matches_shared_scorer(pred):
    refs = [1.0, 2.0, 3.0]
    for tol, expected in score_file(refs, pred, [2.01]).items():
        events = event_counts(np.array(refs), pred, [2.01], tol)
        assert {key: len(v) for key, v in events.items()} == expected


def test_global_matching_gaps_and_tempo():
    beats = [float(t) for t in range(1, 20)] + list(np.arange(19.5, 29.5, 0.5))
    pred = [t + 0.05 for t in beats]
    pred.remove(4.05)
    row = dict(record="sample", length=30000, activity=[[0, 0], [10020, 3]],
               windows=[dict(start=0, end=30000, valid=True, r=beats, bad=0)],
               check=[beats], pred=[pred, []], flat=[4])
    results = {r["group"]: r for r in session(row, 0)}
    assert results["rest"]["fn_raw"] == 1
    assert results["rest"]["fn_100"] == 0
    assert results["exercise"]["fp_100"] == 0
    assert results["exercise_tempo"]["tp_100"] > 0
    assert results["all"]["scored_ms"] == 28000


def test_paired_comparison_needs_enough_beats_in_both_conditions():
    from benchmarking.auricle_summary import participant_deltas

    perfect = dict(tp_100=20, fn_100=0, fp_100=0)
    sparse = dict(tp_100=19, fn_100=0, fp_100=0)
    half = dict(tp_100=10, fn_100=10, fp_100=10)
    first = {"a": perfect, "b": sparse, "c": perfect, "d": perfect}
    second = {"a": half, "b": half, "c": sparse}
    np.testing.assert_equal(participant_deltas(first, second), [-50.0])
