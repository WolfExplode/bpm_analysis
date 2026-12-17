"""Config sanity + validate_params behavior."""
import logging

from pcg.engine import config


def test_default_params_is_dict_of_known_keys():
    assert isinstance(config.DEFAULT_PARAMS, dict)
    assert config.DEFAULT_PARAMS  # non-empty
    # All keys are strings (used as kwargs / dict lookups throughout).
    assert all(isinstance(k, str) for k in config.DEFAULT_PARAMS)


def test_bpm_bounds_are_ordered():
    p = config.DEFAULT_PARAMS
    assert p["min_bpm"] < p["max_bpm"]
    assert p["contractility_bpm_min"] < p["contractility_bpm_max"]


def test_validate_params_warns_once_for_unknown_key(caplog):
    # Reset the module-level dedupe set so this test is order-independent.
    config._warned_unknown_param_keys.clear()
    params = dict(config.DEFAULT_PARAMS)
    params["this_key_does_not_exist"] = 123
    with caplog.at_level(logging.WARNING):
        config.validate_params(params)
        config.validate_params(params)  # second call must NOT warn again
    warnings = [r for r in caplog.records if "this_key_does_not_exist" in r.getMessage()]
    assert len(warnings) == 1
    config._warned_unknown_param_keys.clear()


def test_validate_params_silent_for_known_keys(caplog):
    config._warned_unknown_param_keys.clear()
    with caplog.at_level(logging.WARNING):
        config.validate_params(dict(config.DEFAULT_PARAMS))
    assert not [r for r in caplog.records if "not in DEFAULT_PARAMS" in r.getMessage()]


def test_param_returns_supplied_value():
    assert config.param({"min_bpm": 33}, "min_bpm") == 33


def test_param_falls_back_to_default_when_missing():
    # Empty params -> single source of truth in DEFAULT_PARAMS, never a stale literal.
    assert config.param({}, "min_bpm") == config.DEFAULT_PARAMS["min_bpm"]
    assert config.param({}, "s1_min_sec") == config.DEFAULT_PARAMS["sound_min_sec"]


def test_shared_settings_reach_both_uses_even_with_partial_params():
    links = {
        "use_pair_history": (False, ["contractility_expected_use_history", "s1_s2_expected_use_history"]),
        "s1_min_prominence_ratio": (0.28, ["paired_s1_min_prominence_ratio", "lone_s1_min_prominence_ratio"]),
        "sound_min_sec": (0.02, ["s1_min_sec", "s2_min_sec"]),
        "sound_nominal_sec": (0.07, ["s1_nominal_sec", "s2_nominal_sec"]),
        "sound_max_sec": (0.15, ["s1_max_sec", "s2_max_sec"]),
        "phase_duration_clamp_min_sec": (0.01, ["systole_duration_clamp_min_sec", "diastole_duration_clamp_min_sec"]),
        "phase_duration_clamp_max_sec": (4.0, ["systole_duration_clamp_max_sec", "diastole_duration_clamp_max_sec"]),
    }
    for key, (value, names) in links.items():
        for base in ({}, config.DEFAULT_PARAMS):
            params = {**base, key: value}
            assert all(config.param(params, name) == value for name in names)


def test_derived_settings_follow_tuning():
    p = dict(config.DEFAULT_PARAMS, lone_s1_rhythm_share=0.75, stability_strength=0.25, sound_max_sec=0.14)
    assert config.param(p, "lone_s1_rhythm_weight") == 0.75
    assert config.param(p, "lone_s1_amplitude_weight") == 0.25
    assert config.param(p, "stability_confidence_floor") == 0.75
    assert config.param(p, "stability_confidence_ceiling") == 1.25
    assert config.param(p, "pass3_state_s1_window_ms") == config.param(p, "pass3_state_s2_window_ms") == 140


def test_old_overrides_take_priority_only_for_their_own_use(caplog):
    keys = config._SHARED.keys() | config._DERIVED.keys()
    assert keys.isdisjoint(config.DEFAULT_PARAMS)
    legacy = {key: 0 for key in keys}
    config.validate_params(legacy)
    assert not caplog.records
    assert all(config.param({**config.DEFAULT_PARAMS, **legacy}, key) == 0 for key in keys)
    p = {"sound_max_sec": 0.15, "s2_max_sec": 0.11, "pass3_state_s2_window_ms": 130}
    assert config.param(p, "s1_max_sec") == 0.15
    assert config.param(p, "s2_max_sec") == 0.11
    assert config.param(p, "pass3_state_s1_window_ms") == 150
    assert config.param(p, "pass3_state_s2_window_ms") == 130


def test_param_unknown_key_raises():
    import pytest
    with pytest.raises(KeyError):
        config.param({}, "totally_made_up_key")


def test_parameter_groups_are_disjoint_and_reloadable():
    from pcg.analysis import current_config_params

    groups = config.MODEL_PARAMS, config.ALGORITHM_PARAMS, config.DIAGNOSTIC_PARAMS
    assert sum(map(len, groups)) == len(config.DEFAULT_PARAMS)
    assert {key: value for group in groups for key, value in group.items()} == config.DEFAULT_PARAMS
    assert current_config_params() == config.DEFAULT_PARAMS


def test_tuning_groups_are_disjoint_and_complete():
    groups = config.TUNING_PARAMS, config.ADVANCED_PARAMS, config.FALLBACK_PARAMS, config.METRIC_PARAMS
    assert sum(map(len, groups)) == len(config.ALGORITHM_PARAMS)
    assert {k: v for group in groups for k, v in group.items()} == config.ALGORITHM_PARAMS


def test_retired_defaults_and_explicit_legacy_overrides(caplog):
    old = config._LEGACY_DEFAULTS
    assert old.keys().isdisjoint(config.DEFAULT_PARAMS)
    config.validate_params(old)
    assert not caplog.records
    for key, value in old.items():
        assert config.param(config.DEFAULT_PARAMS, key) == value
        assert config.param({key: 0}, key) == 0
