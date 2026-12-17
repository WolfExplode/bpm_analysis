"""Sensitivity summaries should expose offsetting errors and incomplete runs."""

import pandas as pd
import pytest

from pcg.engine import config
from research.sensitivity import variants, summarize


def test_screen_covers_original_detection_and_model_settings():
    base = {**config.DEFAULT_PARAMS, **config._LEGACY_DEFAULTS}
    cases = list(variants(base))
    assert len(cases) == len(set(cases)) == 217
    assert len({k for k, _ in cases}) == 113
    assert all(v != base[k] for k, v in cases)
    assert config.TUNING_PARAMS.keys() <= {k for k, _ in cases}
    assert config.FALLBACK_PARAMS.keys() <= {k for k, _ in cases}


def test_paired_changes_separate_corpora_and_preserve_cancellation():
    rows = []
    for group, name, change in (("manual", "a", 1), ("manual", "b", -1), ("circor", "c", 2)):
        for key, delta in (("baseline", 0), ("setting", change)):
            row = dict(group=group, record=name, key=key, value="0", seed=0, s1=int(delta != 0), s2=0)
            for tol in ("60", "100"):
                row.update({"fn" + tol: 2 + delta, "fp" + tol: 1, "s2fn" + tol: 3 - delta, "s2fp" + tol: 0})
            rows.append(row)
    cases = [("setting", 0)]
    totals, _ = summarize(pd.DataFrame(rows), cases)
    result = totals.iloc[0]
    assert result.local_s1_100 == 0
    assert result.local_s1_100_abs == 2
    assert result.public_s1_60 == 2
    assert result.circor_s2_60 == -2
    assert result.s1 == 3
    with pytest.raises(ValueError, match="Incomplete"):
        summarize(pd.DataFrame(rows[:-1]), cases)


def test_paired_settings_use_the_same_levels_as_individual_trials():
    from research.sensitivity import PAIRS, pair_cases

    base = config.DEFAULT_PARAMS
    cases = set(pair_cases(base))
    individual = set(variants(base))
    assert len(cases) == 4 * len(PAIRS)
    for names, values in cases:
        assert set(zip(names.split("+"), values, strict=True)) <= individual
