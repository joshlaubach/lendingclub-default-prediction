"""Logistic regression on WOE features. It is the deployed candidate.

Coefficients are directly interpretable: since every input is already a WOE
value, the fitted linear combination is a log-odds scorecard by construction.

Fit details (docs/AUDIT.md FIT-01, FIT-03):

- The penalty is L2 with the lbfgs solver. scikit-learn's lbfgs leaves the intercept
  unpenalized, unlike liblinear, so the fitted base rate is not pulled toward 0.5.
- The L1 branch was dropped. In the audit grid L1 did not beat L2 on validation AUC, and
  liblinear is the only solver here that supported it.
- `selection="max_auc"` takes the C with the best validation AUC. `selection="one_se"`
  takes the smallest C (strongest regularization) whose validation AUC is within one
  bootstrap standard error of the best AUC. The standard error is the standard deviation,
  over `n_bootstrap` resamples of the validation rows, of the best-C model's AUC; every C
  is scored on the same resampled rows (a paired bootstrap).
- The grid frame also reports validation calibration-in-the-large (mean predicted minus
  observed default rate) and the calibration slope per C.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from src.models.artifact_io import load_pickle, save_pickle
from src.models.calibration import calibration_slope_intercept

# Kept so notebooks that import it still run: L1 is gone, only the L2 setting remains.
L1_RATIO_GRID = [0.0]
C_GRID = [1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1, 10]
MAX_ITER = 1000
SEED = 42
N_BOOTSTRAP = 200
SELECTIONS = ("max_auc", "one_se")


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c != "target"]


def _bootstrap_auc_se(y_val: np.ndarray, val_scores: list[np.ndarray], best_pos: int,
                      n_bootstrap: int, seed: int) -> float:
    """Standard deviation of the best model's validation AUC over paired resamples."""
    if len(np.unique(y_val)) < 2:
        raise ValueError("the validation target needs both classes for a bootstrap AUC")
    rng = np.random.default_rng(seed)
    n = len(y_val)
    aucs = []
    while len(aucs) < n_bootstrap:
        idx = rng.integers(0, n, n)
        if len(np.unique(y_val[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y_val[idx], val_scores[best_pos][idx]))
    return float(np.std(aucs, ddof=1))


def _pick_one_se(rows: list[dict], se: float, best_pos: int) -> int:
    threshold = rows[best_pos]["val_auc"] - se
    eligible = [i for i, r in enumerate(rows) if r["val_auc"] >= threshold]
    return min(eligible, key=lambda i: rows[i]["C"])


def _fit_grid(c_values: list[float], X_train: pd.DataFrame, y_train: pd.Series, X_val: pd.DataFrame,
              y_val: np.ndarray, max_iter: int, seed: int) -> tuple[list[dict], list, list[np.ndarray]]:
    """One L2 logistic regression per C: the grid rows, the fitted models and validation scores."""
    rows, models, val_scores = [], [], []
    for c in c_values:
        model = LogisticRegression(C=c, solver="lbfgs", max_iter=max_iter, random_state=seed)
        model.fit(X_train, y_train)
        val_prob = model.predict_proba(X_val)[:, 1]
        val_scores.append(val_prob)
        cal = calibration_slope_intercept(y_val, model.decision_function(X_val))
        rows.append({
            "l1_ratio": 0.0, "C": c,
            "train_auc": roc_auc_score(y_train, model.predict_proba(X_train)[:, 1]),
            "val_auc": roc_auc_score(y_val, val_prob),
            "nonzero": int((model.coef_[0] != 0).sum()),
            "val_calibration_in_the_large": float(val_prob.mean() - y_val.mean()),
            "val_calibration_slope": cal["slope"],
        })
        models.append(model)
    return rows, models, val_scores


def tune_logistic(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    *,
    c_grid: list[float] | None = None,
    max_iter: int = MAX_ITER,
    seed: int = SEED,
    selection: str = "max_auc",
    n_bootstrap: int = N_BOOTSTRAP,
) -> dict:
    """Fit an L2 logistic regression for each C and choose one by validation AUC.

    Returns the chosen run's metadata, its fitted model, and a `grid` frame with one row
    per C: train AUC, validation AUC, nonzero coefficients, validation
    calibration-in-the-large and calibration slope. Ties on AUC go to the smaller C.
    `one_se_threshold` and `auc_se` are added when selection is "one_se".
    """
    if selection not in SELECTIONS:
        raise ValueError(f"selection must be one of {SELECTIONS}, got {selection!r}")
    c_values = sorted(C_GRID if c_grid is None else c_grid)
    feature_cols = get_feature_columns(train_df)
    X_train, y_train = train_df[feature_cols], train_df["target"]
    X_val, y_val = val_df[feature_cols], val_df["target"].to_numpy()

    rows, models, val_scores = _fit_grid(c_values, X_train, y_train, X_val, y_val, max_iter, seed)

    # argmax returns the first maximum, and c_values is ascending, so ties go to smaller C.
    best_pos = int(np.argmax([r["val_auc"] for r in rows]))
    chosen_pos, extra = best_pos, {}
    if selection == "one_se":
        se = _bootstrap_auc_se(y_val, val_scores, best_pos, n_bootstrap, seed)
        chosen_pos = _pick_one_se(rows, se, best_pos)
        extra = {"auc_se": se, "one_se_threshold": rows[best_pos]["val_auc"] - se}
    chosen = rows[chosen_pos]
    return {
        "l1_ratio": 0.0, "C": chosen["C"], "val_auc": chosen["val_auc"],
        "model": models[chosen_pos], "grid": pd.DataFrame(rows),
        "selection": selection, "best_auc_C": rows[best_pos]["C"], **extra,
    }


def train_logistic(train_df: pd.DataFrame, val_df: pd.DataFrame, **tune_kwargs) -> dict:
    """Tune, then report the chosen model. `tune_kwargs` go to `tune_logistic`."""
    feature_cols = get_feature_columns(train_df)
    best = tune_logistic(train_df, val_df, **tune_kwargs)
    train_auc = roc_auc_score(train_df["target"], best["model"].predict_proba(train_df[feature_cols])[:, 1])
    return {
        "model": best["model"],
        "feature_columns": feature_cols,
        "hyperparams": {"l1_ratio": best["l1_ratio"], "C": best["C"], "selection": best["selection"]},
        "train_auc": train_auc,
        "val_auc": best["val_auc"],
        "grid": best["grid"],
    }


def save_model(result: dict, path: str | Path) -> None:
    save_pickle(result, path)


def load_model(path: str | Path) -> dict:
    return load_pickle(path)
