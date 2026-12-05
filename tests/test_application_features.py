import numpy as np
import pandas as pd
import pytest

from src.features.application_features import (
    allowed_columns,
    application_dtype_map,
    assert_no_excluded,
    derive_application_features,
    excluded_columns,
    feature_set,
)


def _raw_frame() -> pd.DataFrame:
    return pd.DataFrame({
        "issue_d": ["Jan-2015", "Mar-2015", "Jun-2015", "Jun-2015"],
        "earliest_cr_line": ["Jan-2005", "Sep-1989", None, "not a date"],
        "fico_range_low": [680.0, 700.0, 660.0, np.nan],
        "fico_range_high": [684.0, 704.0, 664.0, 664.0],
    })


def _all_set_columns(config) -> list[str]:
    sets = config["application_model"]["feature_sets"]
    return sorted(set(sets["compact"]) | set(sets["compact_no_home"]))


def _candidate_frame(config) -> tuple[pd.DataFrame, dict[str, str]]:
    columns = _all_set_columns(config) + ["grade", "int_rate", "addr_state", "mort_acc", "all_util"]
    df = pd.DataFrame({c: [1.0, 2.0] for c in columns})
    df["fico_range_low"] = [680.0, 690.0]
    df["fico_range_high"] = [684.0, 694.0]
    dtype_map = {c: "numeric" for c in df.columns}
    return df, dtype_map


def test_fico_score_is_the_midpoint_of_the_range():
    out = derive_application_features(_raw_frame())

    assert out.loc[0, "fico_score"] == 682.0
    assert out.loc[1, "fico_score"] == 702.0


def test_fico_score_is_missing_when_one_bound_is_missing():
    out = derive_application_features(_raw_frame())

    assert np.isnan(out.loc[3, "fico_score"])


def test_credit_history_months_counts_whole_months_to_the_issue_month():
    out = derive_application_features(_raw_frame())

    assert out.loc[0, "credit_history_months"] == 120.0
    assert out.loc[1, "credit_history_months"] == (2015 - 1989) * 12 + (3 - 9)


def test_credit_history_months_is_nan_for_missing_or_unparseable_dates():
    out = derive_application_features(_raw_frame())

    assert np.isnan(out.loc[2, "credit_history_months"])
    assert np.isnan(out.loc[3, "credit_history_months"])


def test_derive_does_not_mutate_the_input_and_keeps_other_columns():
    raw = _raw_frame()
    before = raw.copy()

    out = derive_application_features(raw)

    pd.testing.assert_frame_equal(raw, before)
    assert "fico_score" not in raw.columns
    assert set(raw.columns) <= set(out.columns)


def test_excluded_columns_cover_every_config_list(config):
    excluded = excluded_columns(config)

    assert {"grade", "int_rate", "all_util", "addr_state", "fico_range_low", "total_pymnt"} <= excluded


def test_derived_features_and_compact_inputs_are_not_excluded(config):
    excluded = excluded_columns(config)

    assert not excluded & {"fico_score", "credit_history_months", "home_ownership", "annual_inc"}


def test_allowed_columns_drops_exclusions_and_keeps_other_candidates(config):
    df, dtype_map = _candidate_frame(config)

    allowed = allowed_columns(df, config, dtype_map)

    assert "mort_acc" in allowed
    assert not set(allowed) & {"grade", "int_rate", "addr_state", "all_util", "fico_range_low"}


def test_allowed_columns_adds_derived_features_present_in_the_frame(config):
    df, dtype_map = _candidate_frame(config)
    df = df.assign(credit_history_months=5.0)

    allowed = allowed_columns(df, config, dtype_map)

    assert allowed.count("credit_history_months") == 1


def test_every_configured_feature_set_resolves_without_excluded_columns(config):
    df, dtype_map = _candidate_frame(config)
    for name in config["application_model"]["feature_sets"]:
        columns = feature_set(name, df, config, application_dtype_map(dtype_map, config))
        assert_no_excluded(columns, config)
        assert columns


def test_compact_no_home_is_compact_minus_home_ownership(config):
    df, dtype_map = _candidate_frame(config)
    schema = application_dtype_map(dtype_map, config)

    compact = feature_set("compact", df, config, schema)
    no_home = feature_set("compact_no_home", df, config, schema)

    assert len(compact) == 13
    assert [c for c in compact if c != "home_ownership"] == no_home


def test_full_feature_set_equals_all_allowed_columns(config):
    df, dtype_map = _candidate_frame(config)
    schema = application_dtype_map(dtype_map, config)

    assert feature_set("full", df, config, schema) == allowed_columns(df, config, schema)


def test_feature_set_rejects_an_unknown_name(config):
    df, dtype_map = _candidate_frame(config)

    with pytest.raises(ValueError, match="unknown feature set"):
        feature_set("tiny", df, config, dtype_map)


def test_feature_set_raises_when_a_listed_column_is_missing(config):
    df, dtype_map = _candidate_frame(config)

    with pytest.raises(ValueError, match="not allowed or not present"):
        feature_set("compact", df.drop(columns=["dti"]), config, dtype_map)


def test_assert_no_excluded_raises_and_names_the_column(config):
    with pytest.raises(ValueError, match="int_rate"):
        assert_no_excluded(["dti", "int_rate"], config)


def test_assert_no_excluded_passes_for_clean_columns(config):
    assert_no_excluded(["dti", "fico_score"], config)


def test_application_dtype_map_adds_derived_and_removes_excluded(config):
    dtype_map = {"dti": "numeric", "grade": "categorical", "fico_range_low": "numeric", "purpose": "categorical"}

    schema = application_dtype_map(dtype_map, config)

    assert schema == {
        "dti": "numeric", "purpose": "categorical",
        "fico_score": "numeric", "credit_history_months": "numeric",
    }
    assert "grade" in dtype_map
