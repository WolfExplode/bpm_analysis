import numpy as np

from benchmarking.ephnogram_frames import IGNORE, window_labels


def test_labels_follow_r_peaks_with_ignored_margins_and_irregular_cycles():
    r = [1.0, 2.0, 3.0, 4.0, 4.4, 5.4, 6.4]  # 4.0 -> 4.4 is an early beat
    y = window_labels(r, s1_lag=0.04, s2_lag=0.35, n_frames=700)
    assert (y[:100] == IGNORE).all()  # before the first R-peak
    assert y[104] == 1 and y[135] == 2  # S1 at R + 40 ms, S2 at R + 350 ms
    assert y[109] == IGNORE  # 50 ms from the S1 centre: timing margin
    assert y[160] == 0  # diastole
    assert (y[400:437] == IGNORE).all()  # the early cycle, including its S1
    assert y[444] == 1 and y[500] == 0  # the next cycle is regular again
    assert (y[640:] == IGNORE).all()  # after the last R-peak


def test_too_few_beats_are_all_ignored():
    assert (window_labels([1.0, 2.0], 0.04, 0.3, 300) == IGNORE).all()


def test_implausible_template_timing_is_rejected():
    from benchmarking.ephnogram_frames import plausible_timing
    assert plausible_timing({"s1_lag": 0.04, "s2_lag": 0.30, "hr_med": 100.0})
    assert not plausible_timing({"s1_lag": 0.01, "s2_lag": 0.30, "hr_med": 100.0})  # S1 on the R-peak
    assert not plausible_timing({"s1_lag": 0.04, "s2_lag": 0.40, "hr_med": 100.0})  # systole > half of 0.6 s
    assert not plausible_timing({"s1_lag": 0.04, "s2_lag": float("nan"), "hr_med": 100.0})
