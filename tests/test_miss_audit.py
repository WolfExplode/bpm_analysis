import numpy as np
from research import miss_audit as audit


def test_matches_keep_earlier_prediction_on_ties_and_do_not_reuse():
    hits = audit.matches(np.array([0.5, 0.55, 0.57]), np.array([0.4375, 0.5625]))
    np.testing.assert_allclose(hits, [0.4375, 0.5625, np.nan])


def test_ablation_categories_have_priority_and_preserve_collisions():
    hits = dict(s1=True, varying=True, free=True)
    assert audit.reason(hits, 1, 1, True).startswith("One prediction")
    assert audit.reason(hits, 1, 1, False).startswith("Removing phase")
    assert audit.reason(dict.fromkeys(hits, False), -2, 1, False).startswith("Fusion blocks")


def test_recovery_depends_on_final_match_and_before_repair_snapshot():
    hits = dict(baseline=False, painted=False, selected=True, early=True)
    assert audit.recovery(hits) == "Both missed"
    hits["baseline"] = True
    assert audit.recovery(hits) == "Noise repair"
    hits["painted"] = True
    assert audit.recovery(hits) == "Already in preliminary picks"
    hits["early"] = False
    assert audit.recovery(hits) == "Added by candidate decoder"
