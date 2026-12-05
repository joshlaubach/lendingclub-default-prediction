import numpy as np
import pandas as pd
import pytest

from src.models.lr_diagnostics import coefficient_table, correlated_pairs, vif_table
from src.models.train_logistic import (
    C_GRID, L1_RATIO_GRID, load_model, save_model, train_logistic, tune_logistic,
)


def woe_frame(n=3000, seed=0):
    """Three independent WOE-like features; default risk falls as a and b rise."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 3)), columns=["a", "b", "c"])
    p = 1 / (1 + np.exp(1.5 + 0.8 * X["a"] + 0.4 * X["b"]))
    X["target"] = rng.binomial(1, p)
    return X


def test_coefficient_table_flags_positive_coefficients_only():
    t = coefficient_table(np.array([-0.5, 0.2, 0.0]), ["a", "b", "c"])
    assert t.loc["b", "wrong_sign"]
    assert not t.loc["a", "wrong_sign"]
    assert not t.loc["c", "wrong_sign"]


def test_coefficient_table_sorts_by_size_and_shares_sum_to_one():
    t = coefficient_table(np.array([-0.1, 0.6, -0.3]), ["a", "b", "c"])
    assert list(t.index) == ["b", "c", "a"]
    assert np.isclose(t["weight_share"].sum(), 1.0)


def test_coefficient_table_handles_all_zero_coefficients():
    t = coefficient_table(np.zeros(2), ["a", "b"])
    assert (t["weight_share"] == 0).all()


def test_correlated_pairs_finds_a_copied_column():
    X = woe_frame().drop(columns="target")
    X["a_copy"] = X["a"] + np.random.default_rng(1).normal(scale=0.05, size=len(X))
    pairs = correlated_pairs(X, 0.9)
    assert len(pairs) == 1
    assert {pairs.loc[0, "feature_a"], pairs.loc[0, "feature_b"]} == {"a", "a_copy"}


def test_correlated_pairs_is_empty_for_independent_columns():
    X = woe_frame().drop(columns="target")
    assert correlated_pairs(X, 0.9).empty


def test_vif_is_near_one_for_independent_columns():
    X = woe_frame().drop(columns="target")
    assert (vif_table(X) < 1.1).all()


def test_vif_is_infinite_for_identical_columns():
    X = woe_frame().drop(columns="target")
    X["a_twin"] = X["a"]
    vif = vif_table(X)
    assert np.isinf(vif["a"]) and np.isinf(vif["a_twin"])
    assert np.isfinite(vif["b"])


def test_tune_logistic_returns_one_grid_row_per_setting():
    df = woe_frame()
    best = tune_logistic(df.iloc[:2000], df.iloc[2000:])
    grid = best["grid"]
    assert len(grid) == len(C_GRID) * len(L1_RATIO_GRID)
    assert set(grid.columns) == {
        "l1_ratio", "C", "train_auc", "val_auc", "nonzero",
        "val_calibration_in_the_large", "val_calibration_slope",
    }
    assert best["val_auc"] == grid["val_auc"].max()


def test_lbfgs_fit_matches_the_training_base_rate_at_weak_regularization():
    df = woe_frame()
    train = df.iloc[:2000]
    best = tune_logistic(train, df.iloc[2000:], c_grid=[10.0])
    mean_pred = best["model"].predict_proba(train[["a", "b", "c"]])[:, 1].mean()
    assert abs(mean_pred - train["target"].mean()) < 5e-4


def test_strong_regularization_gives_calibration_slope_above_one():
    df = woe_frame()
    grid = tune_logistic(df.iloc[:2000], df.iloc[2000:])["grid"].sort_values("C")
    assert grid["val_calibration_slope"].iloc[0] > grid["val_calibration_slope"].iloc[-1]


def test_one_se_selection_picks_a_c_no_larger_than_max_auc_selection():
    df = woe_frame()
    best = tune_logistic(df.iloc[:2000], df.iloc[2000:], selection="max_auc")
    one_se = tune_logistic(df.iloc[:2000], df.iloc[2000:], selection="one_se", n_bootstrap=50)
    assert one_se["C"] <= best["C"]
    assert one_se["val_auc"] >= one_se["one_se_threshold"]
    assert one_se["auc_se"] > 0


def test_unknown_selection_rule_raises():
    df = woe_frame()
    with pytest.raises(ValueError):
        tune_logistic(df.iloc[:2000], df.iloc[2000:], selection="min_loss")


def test_train_logistic_accepts_tuning_keywords_and_reports_selection():
    df = woe_frame()
    result = train_logistic(
        df.iloc[:2000], df.iloc[2000:], c_grid=[0.01, 1.0], selection="one_se", n_bootstrap=20
    )
    assert result["hyperparams"]["selection"] == "one_se"
    assert result["hyperparams"]["C"] in (0.01, 1.0)
    assert result["feature_columns"] == ["a", "b", "c"]


def test_model_pickle_round_trip_through_the_shared_helper(tmp_path):
    df = woe_frame()
    result = train_logistic(df.iloc[:2000], df.iloc[2000:], c_grid=[1.0])
    save_model(result, tmp_path / "m.pkl")
    loaded = load_model(tmp_path / "m.pkl")
    assert loaded["hyperparams"] == result["hyperparams"]


def test_bootstrap_auc_se_rejects_a_single_class_validation_target():
    from src.models.train_logistic import _bootstrap_auc_se

    y = np.zeros(40, dtype=int)

    with pytest.raises(ValueError, match="both classes"):
        _bootstrap_auc_se(y, [np.linspace(0, 1, 40)], 0, 5, 0)
