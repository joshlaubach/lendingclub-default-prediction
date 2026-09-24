import numpy as np
import pandas as pd
import pytest

from src.models import train_gbm as tg
from src.models.gbm_diagnostics import comparison_table, importance_table, screened_raw_columns


def raw_frame(n=3000, seed=0):
    """Two numeric columns and one category. Default depends on x1 and on the category."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "x1": rng.normal(size=n),
        "x2": rng.normal(size=n),
        "grade": rng.choice(["A", "B", "C"], n),
    })
    logit = -1.5 + 1.0 * df["x1"] + 0.8 * (df["grade"] == "C")
    df["target"] = rng.binomial(1, 1 / (1 + np.exp(-logit)))
    return df


DTYPES = {"x1": "numeric", "x2": "numeric", "grade": "categorical"}


@pytest.fixture
def small_grid(monkeypatch):
    monkeypatch.setattr(tg, "LEARNING_RATE_GRID", [0.1])
    monkeypatch.setattr(tg, "MAX_DEPTH_GRID", [1, 3])
    monkeypatch.setattr(tg, "MIN_CHILD_SAMPLES_GRID", [20, 200])
    monkeypatch.setattr(tg, "MAX_TREES", 200)


def test_screened_raw_columns_drops_the_suffix_and_the_target():
    cols = ["a_woe", "b_woe", "target"]
    assert screened_raw_columns(cols, ["b_woe", "a_woe"]) == ["a", "b"]


def test_screened_raw_columns_raises_when_file_and_model_disagree():
    with pytest.raises(ValueError, match="disagree"):
        screened_raw_columns(["a_woe", "b_woe", "target"], ["a_woe", "c_woe"])


def test_screened_raw_columns_raises_on_a_column_without_the_suffix():
    with pytest.raises(ValueError, match="suffix"):
        screened_raw_columns(["a", "target"], ["a"])


def test_tune_gbm_returns_one_grid_row_per_setting(small_grid):
    df = raw_frame()
    best = tg.tune_gbm(df.iloc[:2000], df.iloc[2000:], DTYPES)
    grid = best["grid"]
    assert len(grid) == 1 * 2 * 2
    assert set(grid.columns) == {"learning_rate", "max_depth", "min_child_samples", "train_auc", "val_auc", "best_iteration"}
    assert best["val_auc"] == grid["val_auc"].max()
    assert (grid["best_iteration"] <= tg.MAX_TREES).all()


def test_training_curve_has_one_row_per_tree_and_starts_at_one(small_grid):
    df = raw_frame()
    best = tg.tune_gbm(df.iloc[:2000], df.iloc[2000:], DTYPES)
    curve = best["curve"]
    assert curve["tree"].iloc[0] == 1
    assert list(curve.columns) == ["tree", "val_auc", "val_logloss"]
    # Early stopping keeps training for the patience window past the chosen tree.
    assert len(curve) >= best["model"].best_iteration_


def test_refit_uses_only_the_kept_columns(small_grid):
    df = raw_frame()
    result = tg.refit_gbm(df.iloc[:2000], df.iloc[2000:], DTYPES, ["x1", "grade"],
                          {"learning_rate": 0.1, "max_depth": 3, "min_child_samples": 20})
    assert result["numeric_cols"] == ["x1"]
    assert result["categorical_cols"] == ["grade"]
    assert len(result["grid"]) == 1


def test_refit_rejects_a_column_that_is_not_a_candidate(small_grid):
    df = raw_frame()
    with pytest.raises(ValueError, match="not candidate"):
        tg.refit_gbm(df.iloc[:2000], df.iloc[2000:], DTYPES, ["x1", "nope"],
                     {"learning_rate": 0.1, "max_depth": 3, "min_child_samples": 20})


def test_importance_table_ranks_the_informative_features_first(small_grid):
    df = raw_frame()
    result = tg.train_gbm(df.iloc[:2000], df.iloc[2000:], DTYPES)
    table = importance_table(result["model"])
    assert np.isclose(table["gain_share"].sum(), 1.0)
    assert table.index[-1] == "x2"
    assert table.loc["x1", "gain"] > table.loc["x2", "gain"]


def test_comparison_table_reports_the_gap_to_the_first_model():
    t = comparison_table({
        "lr": {"train_auc": 0.68, "val_auc": 0.70},
        "gbm": {"train_auc": 0.73, "val_auc": 0.71},
    })
    assert t.loc["lr", "val_gap_to_first"] == 0
    assert np.isclose(t.loc["gbm", "val_gap_to_first"], 0.01)
