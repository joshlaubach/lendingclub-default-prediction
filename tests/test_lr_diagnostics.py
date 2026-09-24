import numpy as np
import pandas as pd

from src.models.lr_diagnostics import coefficient_table, correlated_pairs, vif_table
from src.models.train_logistic import C_GRID, L1_RATIO_GRID, tune_logistic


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
    assert set(grid.columns) == {"l1_ratio", "C", "train_auc", "val_auc", "nonzero"}
    assert best["val_auc"] == grid["val_auc"].max()


def test_strong_l1_penalty_zeroes_more_coefficients_than_weak():
    df = woe_frame()
    grid = tune_logistic(df.iloc[:2000], df.iloc[2000:])["grid"]
    l1 = grid[grid["l1_ratio"] == 1.0].sort_values("C")
    assert l1["nonzero"].iloc[0] < l1["nonzero"].iloc[-1]
