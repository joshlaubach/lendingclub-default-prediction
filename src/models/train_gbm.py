"""LightGBM on raw (non-WOE) features. It is the comparison model, not the deployed one.

The main model uses the full candidate set from Notebook 2 (103 columns), not just the
columns that passed the information value screen for the logistic regression, because trees
can use weak or interacting signal that a one-variable screen discards. Missing values are
passed through natively: LightGBM learns which way to send a missing value at each split.

Early stopping watches the validation split, and the same split then picks the best
setting, so the reported validation AUC is slightly optimistic.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import lightgbm as lgb
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.features.woe_binning import get_candidate_columns

LEARNING_RATE_GRID = [0.01, 0.05, 0.1, 0.2, 0.5, 1.0]
MAX_DEPTH_GRID = [1, 2, 3, 5, 7]
MIN_CHILD_SAMPLES_GRID = [20, 200, 1000]
MAX_TREES = 2000
EARLY_STOPPING_ROUNDS = 30


def prepare_features(df: pd.DataFrame, numeric_cols: list[str], categorical_cols: list[str]) -> pd.DataFrame:
    X = df[numeric_cols + categorical_cols].copy()
    for c in categorical_cols:
        X[c] = X[c].astype("category")
    return X


def fit_gbm(X_train, y_train, X_val, y_val, categorical_cols, learning_rate, max_depth, min_child_samples):
    """One boosted model, stopped early on validation log loss.

    Validation AUC is recorded after every tree for the training curve. It does not
    decide when to stop (`first_metric_only`).
    """
    model = lgb.LGBMClassifier(
        n_estimators=MAX_TREES,
        learning_rate=learning_rate,
        max_depth=max_depth,
        num_leaves=2 ** max_depth,
        min_child_samples=min_child_samples,
        random_state=42,
        verbosity=-1,
    )
    model.fit(
        X_train,
        y_train,
        eval_X=X_val,
        eval_y=y_val,
        eval_metric=["binary_logloss", "auc"],
        categorical_feature=categorical_cols,
        callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, first_metric_only=True, verbose=False)],
    )
    return model


def training_curve(model) -> pd.DataFrame:
    """Validation AUC and log loss after each tree (one row per tree, starting at 1)."""
    scores = model.evals_result_["valid_0"]
    return pd.DataFrame({
        "tree": range(1, len(scores["auc"]) + 1),
        "val_auc": scores["auc"],
        "val_logloss": scores["binary_logloss"],
    })


def select_columns(
    train_df: pd.DataFrame, dtype_map: dict[str, str] | None, keep: list[str] | None
) -> tuple[list[str], list[str]]:
    """Numeric and categorical candidate columns, optionally limited to those in `keep`."""
    numeric_cols, categorical_cols = get_candidate_columns(train_df, dtype_map)
    if keep is not None:
        missing = set(keep) - set(numeric_cols) - set(categorical_cols)
        if missing:
            raise ValueError(f"not candidate columns: {sorted(missing)}")
        numeric_cols = [c for c in numeric_cols if c in keep]
        categorical_cols = [c for c in categorical_cols if c in keep]
    return numeric_cols, categorical_cols


def _run(train_df, val_df, dtype_map, keep, settings_list) -> dict:
    """Fit every setting in `settings_list` and return the best by validation AUC.

    The result carries a `grid` frame with one row per setting and the training curve of
    the best model. Ties go to the earlier setting.
    """
    numeric_cols, categorical_cols = select_columns(train_df, dtype_map, keep)
    X_train = prepare_features(train_df, numeric_cols, categorical_cols)
    y_train = train_df["target"]
    X_val = prepare_features(val_df, numeric_cols, categorical_cols)
    y_val = val_df["target"]

    best, rows = None, []
    for settings in settings_list:
        model = fit_gbm(X_train, y_train, X_val, y_val, categorical_cols, **settings)
        train_auc = roc_auc_score(y_train, model.predict_proba(X_train)[:, 1])
        val_auc = roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])
        rows.append({**settings, "train_auc": train_auc, "val_auc": val_auc, "best_iteration": model.best_iteration_})
        if best is None or val_auc > best["val_auc"]:
            best = {"settings": settings, "train_auc": train_auc, "val_auc": val_auc, "model": model}

    best["grid"] = pd.DataFrame(rows)
    best["curve"] = training_curve(best["model"])
    best["numeric_cols"] = numeric_cols
    best["categorical_cols"] = categorical_cols
    return best


def default_settings_grid() -> list[dict]:
    """The full grid of settings: every learning rate, depth and minimum leaf size."""
    return [
        {"learning_rate": lr, "max_depth": depth, "min_child_samples": leaf}
        for lr in LEARNING_RATE_GRID
        for depth in MAX_DEPTH_GRID
        for leaf in MIN_CHILD_SAMPLES_GRID
    ]


def tune_gbm(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    dtype_map: dict[str, str] | None = None,
    keep: list[str] | None = None,
    settings_list: list[dict] | None = None,
) -> dict:
    """Grid search over learning rate, tree depth, and minimum leaf size on validation AUC.

    `settings_list` replaces the default full grid with an explicit list of settings
    (dicts with learning_rate, max_depth and min_child_samples).
    """
    if settings_list is None:
        settings_list = default_settings_grid()
    return _run(train_df, val_df, dtype_map, keep, settings_list)


def _package(best: dict) -> dict:
    model = best["model"]
    return {
        "model": model,
        "numeric_cols": best["numeric_cols"],
        "categorical_cols": best["categorical_cols"],
        "hyperparams": {**best["settings"], "best_iteration": model.best_iteration_},
        "train_auc": best["train_auc"],
        "val_auc": best["val_auc"],
        "grid": best["grid"],
        "curve": best["curve"],
    }


def train_gbm(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    dtype_map: dict[str, str] | None = None,
    keep: list[str] | None = None,
    settings_list: list[dict] | None = None,
) -> dict:
    return _package(tune_gbm(train_df, val_df, dtype_map, keep, settings_list))


def refit_gbm(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    dtype_map: dict[str, str] | None,
    keep: list[str],
    settings: dict,
) -> dict:
    """Fit once with fixed settings on the columns in `keep`, with no search."""
    keys = ("learning_rate", "max_depth", "min_child_samples")
    return _package(_run(train_df, val_df, dtype_map, keep, [{k: settings[k] for k in keys}]))


def save_model(result: dict, path: str | Path) -> None:
    with open(path, "wb") as f:
        pickle.dump(result, f)


def load_model(path: str | Path) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)
