"""Paired checks for the candidate extraction study."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from research.front_end import direct, summarize


def test_direct_placement_keeps_frame_time_and_excludes_boundary():
    envelope = np.zeros(600)
    envelope[370] = 1.0
    probabilities = np.zeros((100, 3))
    probabilities[[46, 54, 60], 1] = 0.8
    result = direct(np.array([300]), envelope, 600, probabilities, 0.3)
    np.testing.assert_array_equal(result, [360])


def test_summary_pairs_files_and_separates_prior_screen():
    rows = pd.DataFrame(
        [
            ("circor_phase", "a.wav", 100, "baseline", 20, 2, 1, 2),
            ("circor_phase", "a.wav", 100, "new", 20, 3, 1, 1),
            ("public", "circor/a.wav", 100, "baseline", 10, 1, 1, 1),
            ("public", "circor/a.wav", 100, "new", 10, 1, 2, 0),
            ("public", "circor/b.wav", 100, "new", 12, 0, 0, 0),
            ("public", "circor/b.wav", 100, "baseline", 11, 1, 0, 0),
        ],
        columns="group record tolerance model tp fn fp flip".split(),
    )
    control = rows[rows.model == "baseline"]
    sampled = [("circor", Path("a.wav"), None, None)]
    totals = summarize(rows, control, sampled, ["new"])
    assert totals.loc[("circor_phase", 100, "new"), "better"] == 1
    assert totals.loc[("public", 100, "new"), "worse"] == 1
    assert totals.loc[("public_unscreened", 100, "new"), "worse"] == 0
    assert totals.loc[("public_unscreened", 100, "new"), "better"] == 1
    with pytest.raises(AssertionError):
        summarize(rows.drop(index=4), control, sampled, ["new"])
