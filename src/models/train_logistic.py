"""Logistic regression on WOE features. It is the deployed candidate.

Coefficients are directly interpretable: since every input is already a WOE
value, the fitted linear combination is a log-odds scorecard by construction.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

# l1_ratio=0 -> pure L2, l1_ratio=1 -> pure L1 (liblinear supports both, not
# elastic-net in between. See sklearn>=1.8's l1_ratio-based penalty API).
L1_RATIO_GRID = [0.0, 1.0]
C_GRID = [1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1, 10]


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c != "target"]


def tune_logistic(train_df: pd.DataFrame, val_df: pd.DataFrame) -> dict:
    """Grid search penalty/C via validation AUC.

    Returns the best run's metadata plus a `grid` frame with one row per setting: train
    AUC, validation AUC, and the number of nonzero coefficients. Ties go to the earlier
    setting.
    """
    feature_cols = get_feature_columns(train_df)
    X_train, y_train = train_df[feature_cols], train_df["target"]
    X_val, y_val = val_df[feature_cols], val_df["target"]

    best, rows = None, []
    for l1_ratio in L1_RATIO_GRID:
        for c in C_GRID:
            model = LogisticRegression(
                l1_ratio=l1_ratio, C=c, solver="liblinear", max_iter=1000, random_state=42
            )
            model.fit(X_train, y_train)
            train_auc = roc_auc_score(y_train, model.predict_proba(X_train)[:, 1])
            val_auc = roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])
            rows.append({
                "l1_ratio": l1_ratio, "C": c, "train_auc": train_auc, "val_auc": val_auc,
                "nonzero": int((model.coef_[0] != 0).sum()),
            })
            if best is None or val_auc > best["val_auc"]:
                best = {"l1_ratio": l1_ratio, "C": c, "val_auc": val_auc, "model": model}
    best["grid"] = pd.DataFrame(rows)
    return best


def train_logistic(train_df: pd.DataFrame, val_df: pd.DataFrame) -> dict:
    feature_cols = get_feature_columns(train_df)
    best = tune_logistic(train_df, val_df)

    train_auc = roc_auc_score(train_df["target"], best["model"].predict_proba(train_df[feature_cols])[:, 1])

    return {
        "model": best["model"],
        "feature_columns": feature_cols,
        "hyperparams": {"l1_ratio": best["l1_ratio"], "C": best["C"]},
        "train_auc": train_auc,
        "val_auc": best["val_auc"],
        "grid": best["grid"],
    }


def save_model(result: dict, path: str | Path) -> None:
    with open(path, "wb") as f:
        pickle.dump(result, f)


def load_model(path: str | Path) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)
