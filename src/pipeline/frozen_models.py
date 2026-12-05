"""Frozen comparison models for the single test evaluation.

`fit_comparison_models` fits, on the same training window and validation split as the
deployed model, everything the test blocks are compared with: the other compact variant,
the full and pricing-aware logistic regressions, the simple benchmarks, an application-time
LightGBM, and the incremental-value combiners. Each model carries a calibrator fitted on
validation with the deployed calibration method, so Brier score and log loss compare
models on equal terms. Nothing here touches a test block; `src.pipeline.evaluate_test`
scores the saved objects.

These objects are pickled for training-side use only. Serving reads the JSON artifact.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from src.features.woe_binning import transform
from src.models.benchmarks import fit_benchmark
from src.models.calibration import METHODS, apply_calibration, fit_intercept_shift, fit_platt
from src.models.metrics import pd_to_logit
from src.models.train_gbm import fit_gbm, prepare_features, select_columns
from src.pipeline.candidates import PRICING_AWARE, candidate_columns, fit_woe_lr, iv_threshold_for

DEPLOYED = "deployed"
GBM_NAME = "lightgbm_full"
COMPACT_SETS = ("compact", "compact_no_home")
COMBINER_LOGIT = "deployed_logit"
CONST = "const"


def fit_calibration(method: str, y, logit) -> dict:
    """Calibration parameters in the form the artifact stores and the scorer applies."""
    if method == "none":
        return {"method": "none"}
    if method == "intercept_shift":
        return {"method": "intercept_shift", "shift": fit_intercept_shift(y, logit)}
    if method == "platt":
        return fit_platt(y, logit)
    raise ValueError(f"unknown calibration method {method!r}; expected one of {METHODS}")


def lr_entry(fitted: dict, calibration: dict) -> dict:
    """The parts of a `fit_woe_lr` or `fit_benchmark` result needed to score a new frame."""
    return {
        "kind": "woe_lr", "columns": list(fitted["columns"]), "woe_map": fitted["woe_map"],
        "model": fitted["model"], "feature_columns": list(fitted["feature_columns"]),
        "calibration": calibration,
    }


def score_logit_entry(entry: dict, df: pd.DataFrame) -> np.ndarray:
    """Uncalibrated logit of a frozen model on any frame."""
    if entry["kind"] == "woe_lr":
        x = transform(df, entry["woe_map"])
        return entry["model"].decision_function(x[entry["feature_columns"]])
    x = prepare_features(df, entry["numeric_cols"], entry["categorical_cols"])
    return pd_to_logit(entry["model"].predict_proba(x)[:, 1])


def score_entry(entry: dict, df: pd.DataFrame) -> np.ndarray:
    """Calibrated PD of a frozen model on any frame."""
    return apply_calibration(score_logit_entry(entry, df), entry["calibration"])


def fit_lightgbm(train: pd.DataFrame, val: pd.DataFrame, dtype_map: dict, config: dict, method: str) -> tuple[dict, np.ndarray]:
    """Application-time LightGBM on the `full` columns, best of `model_selection.gbm_grid`.

    The grid is searched in `itertools.product` order and ties on validation AUC go to the
    earlier setting. Returns the frozen entry and its calibrated validation PDs.
    """
    keep = candidate_columns("full", train, config, dtype_map)
    numeric_cols, categorical_cols = select_columns(train, dtype_map, keep)
    x_train = prepare_features(train, numeric_cols, categorical_cols)
    x_val = prepare_features(val, numeric_cols, categorical_cols)
    y_val = val["target"]

    grid = config["model_selection"]["gbm_grid"]
    keys = list(grid)
    best = None
    for values in itertools.product(*(grid[k] for k in keys)):
        settings = dict(zip(keys, values))
        model = fit_gbm(x_train, train["target"], x_val, y_val, categorical_cols, **settings)
        proba = model.predict_proba(x_val)[:, 1]
        auc = float(roc_auc_score(y_val, proba))
        if best is None or auc > best["val_auc"]:
            best = {"model": model, "settings": settings, "val_auc": auc, "proba": proba}

    logit = pd_to_logit(best["proba"])
    calibration = fit_calibration(method, y_val, logit)
    entry = {
        "kind": "gbm", "model": best["model"], "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols, "calibration": calibration,
        "hyperparams": {**best["settings"], "best_iteration": int(best["model"].best_iteration_)},
    }
    return entry, apply_calibration(logit, calibration)


def _fit_lr_candidate(name: str, train, val, dtype_map, config, method) -> tuple[dict, np.ndarray]:
    columns = candidate_columns(name, train, config, dtype_map)
    fitted = fit_woe_lr(train, val, columns, dtype_map, config, iv_threshold=iv_threshold_for(name, config))
    calibration = fit_calibration(method, val["target"], fitted["val_logit"])
    return lr_entry(fitted, calibration), apply_calibration(fitted["val_logit"], calibration)


def _fit_benchmarks(train, val, dtype_map, config, method) -> dict[str, tuple[dict, np.ndarray]]:
    sel = config["model_selection"]
    woe_settings = {k: config["woe"][k] for k in ("n_initial_bins", "min_bin_population_pct")}
    out = {}
    for name, columns in sel["benchmarks"].items():
        fitted = fit_benchmark(train, val, list(columns), woe_settings, seed=sel["seed"], dtype_map=dtype_map)
        logit = pd_to_logit(fitted["val_pred"])
        calibration = fit_calibration(method, val["target"], logit)
        out[name] = (lr_entry(fitted, calibration), apply_calibration(logit, calibration))
    return out


def fit_comparison_models(
    train: pd.DataFrame, val: pd.DataFrame, dtype_map: dict, config: dict, *,
    deployed_feature_set: str, method: str,
) -> tuple[dict[str, dict], dict[str, np.ndarray]]:
    """Every comparison model as a frozen entry, plus its calibrated validation PDs."""
    others = [s for s in COMPACT_SETS if s != deployed_feature_set]
    fitted = {n: _fit_lr_candidate(n, train, val, dtype_map, config, method) for n in [*others, "full", PRICING_AWARE]}
    fitted.update(_fit_benchmarks(train, val, dtype_map, config, method))
    fitted[GBM_NAME] = fit_lightgbm(train, val, dtype_map, config, method)
    entries = {name: entry for name, (entry, _) in fitted.items()}
    val_pds = {name: pd_ for name, (_, pd_) in fitted.items()}
    return entries, val_pds


def _dummies(series: pd.Series, column: str, levels: list) -> pd.DataFrame:
    """One-hot columns for every level except the first, which is the reference."""
    return pd.DataFrame({f"{column}_{lvl}": (series == lvl).astype(float) for lvl in levels[1:]}, index=series.index)


def dummy_frame(df: pd.DataFrame, combiners: dict) -> pd.DataFrame:
    return _dummies(df[combiners["base_column"]], combiners["base_column"], combiners["levels"])


def fit_combiners(val: pd.DataFrame, raw_logit: np.ndarray, base_column: str) -> dict:
    """Unpenalized logistic fits of y on `base_column` dummies, with and without the logit.

    Fitted on all of validation (ADR-001). Only the coefficients are stored, so the test
    block is scored without refitting.
    """
    levels = sorted(val[base_column].dropna().unique().tolist())
    base_x = _dummies(val[base_column], base_column, levels)
    y = val["target"].to_numpy(dtype=float)
    base = sm.Logit(y, sm.add_constant(base_x, has_constant="add")).fit(disp=0)
    combined_x = base_x.assign(**{COMBINER_LOGIT: np.asarray(raw_logit, dtype=float)})
    combined = sm.Logit(y, sm.add_constant(combined_x, has_constant="add")).fit(disp=0)
    return {
        "base_column": base_column, "levels": levels, "dummy_columns": list(base_x.columns),
        "base_params": base.params.to_dict(), "combined_params": combined.params.to_dict(),
    }


def combiner_predictions(combiners: dict, df: pd.DataFrame, raw_logit: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Base and combined PDs on `df` from the frozen combiner coefficients.

    A level not seen in validation falls back to the reference level (all dummies zero).
    """
    x = dummy_frame(df, combiners).reindex(columns=combiners["dummy_columns"], fill_value=0.0)
    bp, cp = combiners["base_params"], combiners["combined_params"]
    cols = combiners["dummy_columns"]
    base = expit(bp[CONST] + x.to_numpy() @ np.array([bp[c] for c in cols]))
    combined = expit(
        cp[CONST] + x.to_numpy() @ np.array([cp[c] for c in cols]) + cp[COMBINER_LOGIT] * np.asarray(raw_logit, dtype=float)
    )
    return base, combined
