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
    assert config.param({}, "s1_min_sec") == config.DEFAULT_PARAMS["s1_min_sec"]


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
