"""Does a new score add information beyond a base set of features?

Three tools: a likelihood-ratio test between nested logistic regressions, a paired
bootstrap of the AUC difference between two scores, and an out-of-sample comparison in
which the combiners are fitted on one frame and scored on another.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2

from src.models.evaluate import compute_auc


def category_levels(series: pd.Series) -> list:
    """Sorted non-missing levels. The first is the reference level of `level_indicators`."""
    return sorted(series.dropna().unique().tolist())


def level_indicators(series: pd.Series, column: str, levels: list) -> pd.DataFrame:
    """One indicator per level except `levels[0]`, the reference.

    The levels come from the frame the model was fitted on, never from `series`, so a frame
    that lacks the reference level still codes its other levels correctly. Missing values and
    levels outside `levels` get all zeros, the same as the reference level.
    """
    return pd.DataFrame(
        {f"{column}_{lvl}": (series == lvl).to_numpy(dtype=float) for lvl in levels[1:]},
        index=series.index,
    )


def _fit_logit(y: np.ndarray, X: pd.DataFrame):
    return sm.Logit(y, sm.add_constant(X, has_constant="add")).fit(disp=0)


def nested_lr_test(y, base_features: pd.DataFrame, new_score) -> dict:
    """Likelihood-ratio test of base features against base plus `new_score`.

    Both models are unpenalized logistic regressions on the same rows. `new_score` may be
    1-D or a 2-D array (one column per added term); df is the number of added columns.
    """
    y = np.asarray(y, dtype=float)
    new = np.asarray(new_score, dtype=float)
    new = new.reshape(len(new), -1)
    if not (len(y) == len(base_features) == len(new)):
        raise ValueError("y, base_features and new_score must have the same number of rows")
    base = base_features.reset_index(drop=True)
    added = pd.DataFrame(new, columns=[f"new_score_{i}" for i in range(new.shape[1])])
    full = pd.concat([base, added], axis=1)

    ll_base = float(_fit_logit(y, base).llf)
    ll_full = float(_fit_logit(y, full).llf)
    df = new.shape[1]
    statistic = max(2.0 * (ll_full - ll_base), 0.0)
    return {
        "lr_statistic": statistic, "df": df, "p_value": float(chi2.sf(statistic, df)),
        "llf_base": ll_base, "llf_full": ll_full,
    }


def paired_auc_difference(
    y, score_a, score_b, n_bootstrap: int = 1000, seed: int = 42, confidence: float = 0.95
) -> dict:
    """AUC(score_a) minus AUC(score_b) with a percentile interval from a paired bootstrap.

    Both scores are evaluated on the same resampled rows. It loops over `compute_auc`
    directly instead of `eval_diagnostics.bootstrap_draws`, which also computes KS and
    Brier score in every resample and is several times slower for this one metric.
    """
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        raise ValueError("paired_auc_difference needs both classes in y; a one-class target has no AUC")
    a, b = np.asarray(score_a), np.asarray(score_b)
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = []
    while len(diffs) < n_bootstrap:
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        diffs.append(compute_auc(y[idx], a[idx]) - compute_auc(y[idx], b[idx]))
    alpha = (1 - confidence) / 2
    return {
        "auc_a": compute_auc(y, a), "auc_b": compute_auc(y, b),
        "difference": compute_auc(y, a) - compute_auc(y, b),
        "ci_low": float(np.quantile(diffs, alpha)),
        "ci_high": float(np.quantile(diffs, 1 - alpha)),
        "confidence": confidence, "n_bootstrap": n_bootstrap,
    }


def out_of_sample_combination(
    fit_frame: pd.DataFrame, eval_frame: pd.DataFrame, base_cols: list[str], score_col: str,
    target_col: str = "target",
) -> dict:
    """Fit base and base+score logistic combiners on `fit_frame`, score `eval_frame`.

    Because the combiners never see `eval_frame`, the AUC gain from adding the score is not
    inflated by in-sample fitting.
    """
    y_fit = fit_frame[target_col].to_numpy(dtype=float)
    y_eval = eval_frame[target_col].to_numpy(dtype=float)
    cols_full = [*base_cols, score_col]
    base_fit = _fit_logit(y_fit, fit_frame[base_cols])
    full_fit = _fit_logit(y_fit, fit_frame[cols_full])
    base_pred = np.asarray(base_fit.predict(sm.add_constant(eval_frame[base_cols], has_constant="add")))
    full_pred = np.asarray(full_fit.predict(sm.add_constant(eval_frame[cols_full], has_constant="add")))
    auc_base, auc_full = compute_auc(y_eval, base_pred), compute_auc(y_eval, full_pred)
    return {
        "auc_base": auc_base, "auc_combined": auc_full, "auc_gain": auc_full - auc_base,
        "base_pred": base_pred, "combined_pred": full_pred,
        "base_params": base_fit.params.to_dict(), "combined_params": full_fit.params.to_dict(),
    }
