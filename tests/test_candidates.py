import numpy as np
import pandas as pd
import pytest

from src.features.woe_binning import infer_feature_dtypes
from src.pipeline.candidates import (
    candidate_columns,
    fit_woe_lr,
    iv_threshold_for,
    reference_woe,
    score_logit,
)

COMPACT_NUMERIC = [
    "fico_score", "annual_inc", "dti", "loan_amnt", "revol_util", "inq_last_6mths",
    "credit_history_months", "delinq_2yrs", "acc_open_past_24mths",
]


def _frame(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.normal(size=n) for c in COMPACT_NUMERIC})
    df["fico_score"] = rng.normal(700, 30, n)
    df["term"] = rng.choice([" 36 months", " 60 months"], n)
    df["purpose"] = rng.choice(["debt_consolidation", "credit_card", "other"], n)
    df["emp_length"] = rng.choice(["< 1 year", "5 years", "10+ years"], n)
    df["home_ownership"] = rng.choice(["RENT", "OWN", "MORTGAGE"], n)
    df["grade"] = rng.choice(list("ABCD"), n)
    df["int_rate"] = rng.normal(13, 4, n)
    df["sub_grade"] = df["grade"] + "1"
    df["installment"] = rng.normal(400, 100, n)
    df["verification_status"] = rng.choice(["Verified", "Not Verified"], n)
    df["addr_state"] = rng.choice(["CA", "NY"], n)
    logit = -2 - 0.03 * (df["fico_score"] - 700)
    df["target"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df


@pytest.fixture
def frames():
    return _frame(4000, 0), _frame(2000, 1)


def test_compact_columns_match_the_config(frames, config):
    train, _ = frames
    dtypes = infer_feature_dtypes(train)
    cols = candidate_columns("compact_no_home", train, config, dtypes)
    assert cols == config["application_model"]["feature_sets"]["compact_no_home"]


def test_full_set_excludes_underwriting_outputs_and_policy_columns(frames, config):
    train, _ = frames
    cols = candidate_columns("full", train, config, infer_feature_dtypes(train))
    assert not {"grade", "sub_grade", "int_rate", "installment", "verification_status", "addr_state"} & set(cols)
    assert "fico_score" in cols


def test_pricing_aware_adds_the_underwriting_outputs(frames, config):
    train, _ = frames
    cols = candidate_columns("pricing_aware", train, config, infer_feature_dtypes(train))
    assert {"grade", "sub_grade", "int_rate", "installment", "verification_status"} <= set(cols)
    assert "addr_state" not in cols


def test_compact_sets_skip_the_iv_screen_and_full_uses_it(config):
    assert iv_threshold_for("compact", config) == -np.inf
    assert iv_threshold_for("compact_no_home", config) == -np.inf
    assert iv_threshold_for("full", config) == config["woe"]["iv_drop_threshold"]


def test_fit_keeps_every_compact_input_and_scores_validation(frames, config):
    train, val = frames
    dtypes = infer_feature_dtypes(train)
    cols = candidate_columns("compact_no_home", train, config, dtypes)
    fitted = fit_woe_lr(train, val, cols, dtypes, config, iv_threshold=iv_threshold_for("compact_no_home", config))
    assert set(fitted["feature_columns"]) == {f"{c}_woe" for c in cols}
    assert set(fitted["reference_woe"]) == set(fitted["feature_columns"])
    assert fitted["C"] in config["model_selection"]["c_grid"]
    np.testing.assert_allclose(score_logit(fitted, val), fitted["val_logit"])
    assert np.all((fitted["val_pred"] > 0) & (fitted["val_pred"] < 1))


def test_fico_coefficient_has_the_expected_sign(frames, config):
    train, val = frames
    dtypes = infer_feature_dtypes(train)
    cols = candidate_columns("compact_no_home", train, config, dtypes)
    fitted = fit_woe_lr(train, val, cols, dtypes, config, iv_threshold=-np.inf)
    coef = dict(zip(fitted["feature_columns"], fitted["model"].coef_[0]))
    # WOE is ln(good / bad), so a strong predictor gets a negative coefficient on default.
    assert coef["fico_score_woe"] < 0


def test_reference_woe_is_the_column_mean():
    x = pd.DataFrame({"a_woe": [0.0, 1.0, 2.0], "b_woe": [-1.0, -1.0, 2.0]})
    assert reference_woe(x) == {"a_woe": 1.0, "b_woe": 0.0}
