"""Diagnostics around the WOE binning (Notebook 05).

The binning itself is in `woe_binning.py`. This module holds what the notebook needs to
examine it: per-bin tables, bootstrap intervals for information value, the residualized
DTI curve, and the comparison of binning settings on the validation split.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

from src.features.woe_binning import (
    EPS,
    fit_categorical_variable,
    fit_numeric_variable,
    fit_woe,
    transform,
)


def bin_table(values: pd.Series, target: pd.Series, edges: np.ndarray) -> pd.DataFrame:
    """One row per bin: size, default rate, WOE, and the bin's share of the information value.

    Totals come from the rows passed in, so a validation table uses validation totals.
    Missing values are left out.
    """
    mask = values.notna()
    values, target = values[mask], target[mask]
    codes = pd.cut(values, bins=edges, labels=False, include_lowest=True)
    total_bad, total_good = target.sum(), (1 - target).sum()

    grouped = pd.DataFrame({"bin": codes, "target": target}).groupby("bin")["target"]
    bad, size = grouped.sum(), grouped.size()
    good = size - bad
    good_share = (good + EPS) / (total_good + EPS)
    bad_share = (bad + EPS) / (total_bad + EPS)
    woe = np.log(good_share / bad_share)

    out = pd.DataFrame({
        "lower": edges[:-1][size.index.astype(int)],
        "upper": edges[1:][size.index.astype(int)],
        "loans": size,
        "default_rate": bad / size,
        "woe": woe,
        "iv_part": (good_share - bad_share) * woe,
    })
    out["mean_value"] = values.groupby(codes).mean()
    return out.reset_index(drop=True)


def fit_edges(values: pd.Series, target: pd.Series, n_bins: int, min_pct: float, enforce_monotone: bool = True):
    """Bin edges from the same procedure the pipeline uses, with the monotone step optional."""
    return fit_numeric_variable(values, target, n_bins, min_pct, enforce_monotone)["edges"]


def bootstrap_iv(
    df: pd.DataFrame, columns: dict[str, str], config: dict, n_bootstrap: int, seed: int
) -> pd.DataFrame:
    """Information value of each column in `n_bootstrap` resamples of the rows.

    `columns` maps a column name to "numeric" or "categorical". The bins are refitted in
    every resample, so the interval includes the variation in the cut points.
    """
    n_bins = config["woe"]["n_initial_bins"]
    min_pct = config["woe"]["min_bin_population_pct"]
    rng = np.random.default_rng(seed)
    target = df["target"].reset_index(drop=True)
    data = df[list(columns)].reset_index(drop=True)

    draws = np.empty((n_bootstrap, len(columns)))
    for b in range(n_bootstrap):
        rows = rng.integers(0, len(df), len(df))
        y = target.iloc[rows].reset_index(drop=True)
        for j, (col, kind) in enumerate(columns.items()):
            x = data[col].iloc[rows].reset_index(drop=True)
            if kind == "numeric":
                draws[b, j] = fit_numeric_variable(x, y, n_bins, min_pct)["iv"]
            else:
                draws[b, j] = fit_categorical_variable(x, y, min_pct)["iv"]
    return pd.DataFrame(draws, columns=list(columns))


def summarize_iv(point: pd.Series, draws: pd.DataFrame, confidence: float) -> pd.DataFrame:
    """Point estimate and percentile interval for each column."""
    tail = (1 - confidence) / 2
    return pd.DataFrame({
        "iv": point[draws.columns],
        "ci_low": draws.quantile(tail),
        "ci_high": draws.quantile(1 - tail),
    }).sort_values("iv", ascending=False)


def residualize(y: pd.Series, controls: pd.DataFrame) -> tuple[pd.Series, float]:
    """Residuals of a linear fit of `y` on `controls`, and the share of variance explained."""
    design = np.column_stack([np.ones(len(controls)), controls.to_numpy(dtype=float)])
    coef, *_ = np.linalg.lstsq(design, y.to_numpy(dtype=float), rcond=None)
    resid = y.to_numpy(dtype=float) - design @ coef
    return pd.Series(resid, index=y.index), 1 - resid.var() / y.var()


def covariates_by_bin(frame: pd.DataFrame, column: str, edges: np.ndarray, summaries: dict[str, str]) -> pd.DataFrame:
    """Average of other columns within each bin of `column`.

    `summaries` maps a column to "mean" or "median".
    """
    codes = pd.cut(frame[column], bins=edges, labels=False, include_lowest=True)
    out = frame.groupby(codes).agg(**{f"{c}": (c, how) for c, how in summaries.items()})
    out.insert(0, column, frame.groupby(codes)[column].mean())
    out.insert(1, "loans", frame.groupby(codes).size())
    return out.reset_index(drop=True)


def compare_settings(
    train: pd.DataFrame, val: pd.DataFrame, config: dict, dtype_map: dict, grid: list[dict]
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Fit WOE bins on train under each setting and score a logistic model on validation.

    Returns one summary row per setting and the validation predictions for each. The model
    is a plain logistic regression on the WOE columns, fitted on train only.
    """
    rows, predictions = [], {}
    for setting in grid:
        cfg = {"woe": {**config["woe"], **setting}}
        woe_map, _ = fit_woe(train, cfg, dtype_map)
        x_train, x_val = transform(train, woe_map), transform(val, woe_map)
        model = LogisticRegression(max_iter=2000).fit(x_train, train["target"])
        p = model.predict_proba(x_val)[:, 1]
        label = setting_label(setting)
        predictions[label] = p
        rows.append({
            "setting": label,
            "features_kept": x_train.shape[1],
            "numeric_bins": sum(len(v["bin_woe"]) for v in woe_map["numeric"].values()),
            "val_auc": roc_auc_score(val["target"], p),
            "val_log_loss": log_loss(val["target"], p),
        })
    return pd.DataFrame(rows), predictions


def setting_label(setting: dict) -> str:
    return f"{setting['n_initial_bins']} bins, {setting['min_bin_population_pct']:.0%} minimum"


def auc_gain_intervals(
    y: np.ndarray, predictions: dict[str, np.ndarray], baseline: str, n_bootstrap: int, confidence: float, seed: int
) -> pd.DataFrame:
    """Validation AUC of each setting minus the baseline's, with a paired bootstrap interval.

    Every setting is scored on the same resampled rows in each draw, so the interval
    reflects the difference between settings and not the noise in the validation sample.
    """
    rng = np.random.default_rng(seed)
    labels = list(predictions)
    gains = {k: np.empty(n_bootstrap) for k in labels}
    for b in range(n_bootstrap):
        rows = rng.integers(0, len(y), len(y))
        base = roc_auc_score(y[rows], predictions[baseline][rows])
        for k in labels:
            gains[k][b] = roc_auc_score(y[rows], predictions[k][rows]) - base
    tail = (1 - confidence) / 2
    point_base = roc_auc_score(y, predictions[baseline])
    return pd.DataFrame({
        "auc_gain": {k: roc_auc_score(y, predictions[k]) - point_base for k in labels},
        "ci_low": {k: np.quantile(gains[k], tail) for k in labels},
        "ci_high": {k: np.quantile(gains[k], 1 - tail) for k in labels},
    })
