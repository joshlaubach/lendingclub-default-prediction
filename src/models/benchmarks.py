"""Simple benchmark models (EVAL-02): grade only, sub_grade plus int_rate, FICO only.

Each benchmark runs the same recipe as the main model on a few named raw columns: WOE
bins fitted on train only, then an L2 logistic regression (lbfgs, unpenalized intercept).
The IV screen is switched off so every named column is kept.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from src.features.woe_binning import fit_woe, transform

DEFAULT_C = 1.0
MAX_ITER = 1000


def fit_benchmark(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    columns: list[str],
    woe_settings: dict,
    *,
    c: float = DEFAULT_C,
    seed: int = 42,
    dtype_map: dict[str, str] | None = None,
) -> dict:
    """Fit WOE plus logistic regression on `columns` and score the validation frame.

    `woe_settings` holds `n_initial_bins` and `min_bin_population_pct`. The IV threshold is
    set to minus infinity (it is 0 in spirit: keep everything), so a column with IV that
    rounds slightly below zero is still kept. Returns the model, the WOE map, the
    feature column names, and validation AUC and predicted PDs.
    """
    missing = [col for col in columns if col not in train_df.columns]
    if missing:
        raise KeyError(f"columns not in train_df: {missing}")
    config = {"woe": {**woe_settings, "iv_drop_threshold": -np.inf}}
    sub_train = train_df[[*columns, "target"]]
    woe_map, _ = fit_woe(sub_train, config, dtype_map)

    X_train = transform(sub_train, woe_map)
    feature_columns = list(X_train.columns)
    model = LogisticRegression(C=c, solver="lbfgs", max_iter=MAX_ITER, random_state=seed)
    model.fit(X_train, train_df["target"])

    val_pred = model.predict_proba(transform(val_df[columns], woe_map)[feature_columns])[:, 1]
    return {
        "model": model,
        "woe_map": woe_map,
        "columns": list(columns),
        "feature_columns": feature_columns,
        "val_auc": float(roc_auc_score(val_df["target"], val_pred)),
        "val_pred": val_pred,
    }
