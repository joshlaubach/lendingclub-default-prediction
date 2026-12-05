"""The fitting recipe shared by model selection and the final export.

A candidate is a named column list. `fit_woe_lr` fits WOE bins on the training rows only,
transforms both frames with them, and tunes an L2 logistic regression on validation AUC
(src/models/train_logistic.py). Selection and finalize both call it, so the exported
model is fitted exactly as the one that was selected.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.application_features import allowed_columns, assert_no_excluded, feature_set
from src.features.woe_binning import fit_woe, transform
from src.models.benchmarks import DEFAULT_C, fit_benchmark
from src.models.train_logistic import tune_logistic

PRICING_AWARE = "pricing_aware"


def candidate_columns(name: str, train: pd.DataFrame, config: dict, dtype_map: dict[str, str]) -> list[str]:
    """Raw input columns of a named candidate.

    compact, compact_no_home and full come from `application_model.feature_sets` and are
    checked against every exclusion. pricing_aware is the full set plus
    `model_selection.pricing_aware_extra_columns`; it is a benchmark and is never deployed.
    """
    if name == PRICING_AWARE:
        extras = list(config["model_selection"]["pricing_aware_extra_columns"])
        base = allowed_columns(train, config, dtype_map)
        return base + [c for c in extras if c not in base]
    columns = feature_set(name, train, config, dtype_map)
    assert_no_excluded(columns, config)
    return columns


def iv_threshold_for(name: str, config: dict) -> float:
    """compact sets keep every listed input; the others use the woe section's IV screen."""
    if name.startswith("compact"):
        configured = config["model_selection"].get("compact_iv_threshold")
        return -np.inf if configured is None else float(configured)
    return float(config["woe"]["iv_drop_threshold"])


def reference_woe(x_train: pd.DataFrame) -> dict[str, float]:
    """Training-mean WOE per model column: the reference applicant for reason codes."""
    return {col: float(x_train[col].mean()) for col in x_train.columns}


def fit_woe_lr(
    train: pd.DataFrame,
    val: pd.DataFrame,
    columns: list[str],
    dtype_map: dict[str, str],
    config: dict,
    *,
    iv_threshold: float,
) -> dict:
    """Fit WOE on `train[columns]`, tune the LR on validation AUC, and score validation.

    Returns the WOE map, the IV table, the fitted model, the model's column names (in
    coefficient order), the tuning grid, the chosen C, the training-mean WOE, and the
    validation logit and predicted PD before any calibration.
    """
    sel = config["model_selection"]
    woe_cfg = {"woe": {**config["woe"], "iv_drop_threshold": iv_threshold}}
    woe_map, iv_summary = fit_woe(train[[*columns, "target"]], woe_cfg, dtype_map)

    x_train = transform(train, woe_map)
    x_val = transform(val, woe_map)
    tuned = tune_logistic(
        x_train.assign(target=train["target"].to_numpy()),
        x_val.assign(target=val["target"].to_numpy()),
        c_grid=list(sel["c_grid"]),
        seed=sel["seed"],
        selection=sel["c_selection"],
        n_bootstrap=sel["n_bootstrap"],
    )
    model = tuned["model"]
    feature_columns = list(x_train.columns)
    val_logit = model.decision_function(x_val[feature_columns])
    return {
        "columns": list(columns),
        "woe_map": woe_map,
        "iv_summary": iv_summary,
        "model": model,
        "feature_columns": feature_columns,
        "grid": tuned["grid"],
        "C": tuned["C"],
        "reference_woe": reference_woe(x_train),
        "val_logit": val_logit,
        "val_pred": 1.0 / (1.0 + np.exp(-val_logit)),
    }


def score_logit(fitted: dict, df: pd.DataFrame) -> np.ndarray:
    """Raw model logit for any frame, using the fitted WOE map."""
    x = transform(df, fitted["woe_map"])
    return fitted["model"].decision_function(x[fitted["feature_columns"]])


WOE_BENCHMARK_KEYS = ("n_initial_bins", "min_bin_population_pct")


def fit_benchmark_models(train: pd.DataFrame, val: pd.DataFrame, dtype_map: dict, config: dict) -> dict[str, dict]:
    """Every `model_selection.benchmarks` entry, fitted with one shared set of WOE settings.

    C is the module default (1.0), not tuned. `fit_benchmark` overrides the IV threshold, so
    only the binning settings in `WOE_BENCHMARK_KEYS` are passed.
    """
    sel = config["model_selection"]
    woe_settings = {k: config["woe"][k] for k in WOE_BENCHMARK_KEYS}
    return {
        name: fit_benchmark(train, val, list(columns), woe_settings, c=DEFAULT_C, seed=sel["seed"], dtype_map=dtype_map)
        for name, columns in sel["benchmarks"].items()
    }
