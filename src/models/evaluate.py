"""Evaluation: discrimination (AUC-ROC), ranking (KS), and calibration
(decile reliability curve, Brier score) on held-out data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve

from src.models.train_gbm import prepare_features


def score_lr(lr_result: dict, df_woe: pd.DataFrame) -> np.ndarray:
    return lr_result["model"].predict_proba(df_woe[lr_result["feature_columns"]])[:, 1]


def score_gbm(gbm_result: dict, df_raw: pd.DataFrame) -> np.ndarray:
    X = prepare_features(df_raw, gbm_result["numeric_cols"], gbm_result["categorical_cols"])
    return gbm_result["model"].predict_proba(X)[:, 1]


def compute_auc(y_true: pd.Series, y_score: np.ndarray) -> float:
    return float(roc_auc_score(y_true, y_score))


def compute_roc_curve(y_true: pd.Series, y_score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return fpr, tpr


def compute_ks(y_true, y_score: np.ndarray) -> float:
    """KS statistic: max separation between the cumulative bad-rate and
    cumulative good-rate distributions across score thresholds.

    `y_true` accepts anything `np.asarray` handles (a Series or a plain array), so this
    also works on the arrays a bootstrap resample hands it.
    """
    df = pd.DataFrame({"y": np.asarray(y_true), "score": y_score}).sort_values("score")
    total_bad = df["y"].sum()
    total_good = (1 - df["y"]).sum()
    cum_bad = df["y"].cumsum() / total_bad
    cum_good = (1 - df["y"]).cumsum() / total_good
    return float((cum_bad - cum_good).abs().max())


def compute_brier(y_true: pd.Series, y_score: np.ndarray) -> float:
    return float(brier_score_loss(y_true, y_score))


def calibration_deciles(y_true: pd.Series, y_score: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    df = pd.DataFrame({"y": y_true.to_numpy(), "score": y_score})
    df["decile"] = pd.qcut(df["score"], n_bins, labels=False, duplicates="drop")
    grouped = df.groupby("decile").agg(
        predicted_rate=("score", "mean"), observed_rate=("y", "mean"), n=("y", "size")
    )
    return grouped.reset_index()
