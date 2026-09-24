"""Diagnostics for the test-set evaluation (Notebook 08).

Two models are scored here: the logistic regression and the all-feature LightGBM, the two
that are saved to disk. A single bootstrap of the row indices drives every check in the
notebook -- the metrics table, the paired GBM-minus-LR comparison, calibration, and the
validation-to-test stability check -- so a resample's models are always compared on the
same rows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.evaluate import compute_auc, compute_brier, compute_ks

METRICS = ["auc", "ks", "brier"]


def point_metrics(y_true, scores: dict[str, np.ndarray]) -> pd.DataFrame:
    """AUC, KS, and Brier score on the full sample, one row per model."""
    rows = [
        {"model": name, "auc": compute_auc(y_true, s), "ks": compute_ks(y_true, s), "brier": compute_brier(y_true, s)}
        for name, s in scores.items()
    ]
    return pd.DataFrame(rows).set_index("model")


def bootstrap_draws(y_true, scores: dict[str, np.ndarray], n_bootstrap: int, seed: int) -> pd.DataFrame:
    """AUC, KS, and Brier score in each of `n_bootstrap` resamples, for every model in `scores`.

    The same row indices are drawn for every model within a resample, so the two models'
    rows for a given `resample` are a paired comparison, not two independent bootstraps.
    """
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    n = len(y_true)
    rows = []
    for b in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        y_b = y_true[idx]
        for name, score in scores.items():
            s_b = score[idx]
            rows.append({
                "resample": b, "model": name,
                "auc": compute_auc(y_b, s_b), "ks": compute_ks(y_b, s_b), "brier": compute_brier(y_b, s_b),
            })
    return pd.DataFrame(rows)


def summarize_metrics(point: pd.DataFrame, draws: pd.DataFrame, confidence: float) -> pd.DataFrame:
    """Point estimate and percentile interval for each model and metric, one row each."""
    alpha = (1 - confidence) / 2
    rows = []
    for model in point.index:
        g = draws[draws["model"] == model]
        for metric in METRICS:
            rows.append({
                "model": model, "metric": metric,
                "estimate": point.loc[model, metric],
                "ci_low": g[metric].quantile(alpha),
                "ci_high": g[metric].quantile(1 - alpha),
            })
    return pd.DataFrame(rows)


def paired_differences(point: pd.DataFrame, draws: pd.DataFrame, model: str, baseline: str, confidence: float) -> pd.DataFrame:
    """`model` minus `baseline` for each metric, from the same resample in both (a paired bootstrap)."""
    alpha = (1 - confidence) / 2
    a = draws[draws["model"] == model].set_index("resample")[METRICS]
    b = draws[draws["model"] == baseline].set_index("resample")[METRICS]
    diff = a - b
    rows = [
        {
            "metric": metric,
            "estimate": point.loc[model, metric] - point.loc[baseline, metric],
            "ci_low": diff[metric].quantile(alpha),
            "ci_high": diff[metric].quantile(1 - alpha),
        }
        for metric in METRICS
    ]
    return pd.DataFrame(rows)


def calibration_edges(score: np.ndarray, n_bins: int) -> np.ndarray:
    """Bucket edges from the quantiles of `score`, fixed once so bootstrap resamples share them."""
    edges = np.quantile(score, np.linspace(0, 1, n_bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    return np.unique(edges)


def calibration_table(y_true, score, edges: np.ndarray) -> pd.DataFrame:
    """Predicted rate, observed rate, and loan count within each fixed bucket."""
    y_true = np.asarray(y_true)
    bucket = pd.cut(score, edges, labels=False, include_lowest=True)
    grouped = pd.DataFrame({"y": y_true, "score": score}).groupby(bucket)
    return pd.DataFrame({
        "predicted_rate": grouped["score"].mean(),
        "observed_rate": grouped["y"].mean(),
        "n": grouped["y"].size(),
    }).rename_axis("bucket").reset_index()


def bootstrap_calibration(y_true, score, edges: np.ndarray, n_bootstrap: int, seed: int) -> pd.DataFrame:
    """Observed rate within each fixed bucket, in each of `n_bootstrap` resamples."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    n = len(y_true)
    draws = []
    for b in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        t = calibration_table(y_true[idx], score[idx], edges)
        t["resample"] = b
        draws.append(t)
    return pd.concat(draws, ignore_index=True)


def summarize_calibration(point: pd.DataFrame, draws: pd.DataFrame, confidence: float) -> pd.DataFrame:
    """Point calibration table with a percentile interval on the observed rate in each bucket."""
    alpha = (1 - confidence) / 2
    out = point.set_index("bucket")[["predicted_rate", "observed_rate", "n"]].copy()
    grouped = draws.groupby("bucket")["observed_rate"]
    out["observed_low"] = grouped.quantile(alpha)
    out["observed_high"] = grouped.quantile(1 - alpha)
    return out.reset_index()
