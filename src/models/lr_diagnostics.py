"""Diagnostics for the logistic regression scorecard (Notebook 06).

The fit itself is in `train_logistic.py`. This module holds the checks on the fitted
coefficients: their signs, and how much the WOE features overlap with each other.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant

# Flag lines. They are project judgments, not properties of the data.
CORRELATION_FLAG = 0.9
VIF_FLAG = 10.0
# Floating-point error keeps an exactly duplicated column from reaching infinity, so a VIF
# above this is reported as infinite.
VIF_INFINITE = 1e10


def coefficient_table(coef: np.ndarray, feature_columns: list[str]) -> pd.DataFrame:
    """One row per feature, largest absolute coefficient first.

    WOE is ln(good/bad), so a higher value means lower risk and the coefficient on the
    log-odds of default should be negative. `wrong_sign` marks a positive coefficient.
    A coefficient of exactly zero (dropped by the L1 penalty) is not a wrong sign.
    `weight_share` is the feature's share of the total absolute coefficient.
    """
    coef = np.asarray(coef, dtype=float).ravel()
    total = np.abs(coef).sum()
    table = pd.DataFrame({
        "coefficient": coef,
        "wrong_sign": coef > 0,
        "weight_share": np.abs(coef) / total if total > 0 else 0.0,
    }, index=pd.Index(feature_columns, name="feature"))
    return table.reindex(table["coefficient"].abs().sort_values(ascending=False).index)


def correlated_pairs(X: pd.DataFrame, threshold: float = CORRELATION_FLAG) -> pd.DataFrame:
    """Each pair of columns whose absolute correlation is above `threshold`, strongest first."""
    corr = X.corr()
    cols = list(corr.columns)
    rows = [
        {"feature_a": cols[i], "feature_b": cols[j], "correlation": corr.iloc[i, j]}
        for i in range(len(cols)) for j in range(i + 1, len(cols))
        if abs(corr.iloc[i, j]) > threshold
    ]
    out = pd.DataFrame(rows, columns=["feature_a", "feature_b", "correlation"])
    return out.reindex(out["correlation"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def vif_table(X: pd.DataFrame) -> pd.Series:
    """Variance inflation factor of each column, largest first.

    A column that another column (or a combination of columns) reproduces exactly gets
    infinity.
    """
    values = add_constant(X.astype(float), has_constant="add").to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        vif = np.array([variance_inflation_factor(values, i + 1) for i in range(X.shape[1])])
    vif[~(vif < VIF_INFINITE)] = np.inf
    return pd.Series(vif, index=X.columns, name="vif").sort_values(ascending=False)
