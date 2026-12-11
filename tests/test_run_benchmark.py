from benchmarking.run_benchmark import compare_file


def _boundaries(times, rate=100):
    return [(round((t - 0.03) * rate), round((t + 0.03) * rate), "S1", {}) for t in times]


def test_predictions_in_noisy_or_unlabelled_time_are_unscored():
    manual = [
        (0.97, 1.03, "S1"), (1.03, 1.97, "diastole"), (1.97, 2.03, "S1"),
        (2.03, 3.0, "diastole"),
        (3.0, 4.0, "noisy"),
        # 4.0-6.0 has no span at all
        (6.0, 6.06, "S1"),
    ]
    result = compare_file(manual, _boundaries([1.0, 2.0, 2.5, 3.5, 5.0, 6.03, 8.0]), 100)
    assert result["matched"] == 3
    assert result["extra_errors"] == 1  # 2.5 s, inside a labelled diastole
    assert result["unscored_extra"] == 3  # 3.5 (noisy), 5.0 (gap) and 8.0 (after the labels)
