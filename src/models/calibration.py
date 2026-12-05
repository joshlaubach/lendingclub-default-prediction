"""Calibration of a logit score: diagnostics, a base-rate shift, and Platt scaling.

All fits are on the logit scale, and every logistic fit here is unpenalized. Fit these on
the validation split only (CLAUDE.md section 3). The parameter dicts are the ones the
serving artifact stores and `src.serving.scorer` applies:

- `{"method": "none"}`
- `{"method": "intercept_shift", "shift": b}`: p = sigmoid(logit + b)
- `{"method": "platt", "slope": a, "intercept": b}`: p = sigmoid(a * logit + b)

Calibration tables and bootstrap intervals are in `eval_diagnostics`
(`calibration_edges`, `calibration_table`); `calibration_summary` below only wires them up.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import brentq
from scipy.special import expit

from src.models.eval_diagnostics import calibration_edges, calibration_table

METHODS = ("none", "intercept_shift", "platt")
SHIFT_BRACKET = 50.0


def _fit_logit_on_score(y, logit) -> tuple[float, float]:
    """Unpenalized logistic regression of `y` on `logit`: returns (intercept, slope)."""
    y = np.asarray(y, dtype=float)
    logit = np.asarray(logit, dtype=float)
    if y.shape != logit.shape:
        raise ValueError("y and logit must have the same length")
    if len(np.unique(y)) < 2:
        raise ValueError("y must contain both classes")
    result = sm.Logit(y, sm.add_constant(logit, has_constant="add")).fit(disp=0)
    return float(result.params[0]), float(result.params[1])


def calibration_slope_intercept(y, logit) -> dict:
    """Slope and intercept of the outcome regressed on the model logit.

    A perfectly calibrated model has slope 1 and intercept 0. Slope above 1 means the
    predictions are too compressed toward the base rate (as under heavy regularization).
    """
    intercept, slope = _fit_logit_on_score(y, logit)
    return {"intercept": intercept, "slope": slope}


def fit_intercept_shift(y, logit) -> float:
    """The shift b with mean(sigmoid(logit + b)) equal to mean(y), solved numerically."""
    y = np.asarray(y, dtype=float)
    logit = np.asarray(logit, dtype=float)
    base_rate = y.mean()
    if not 0.0 < base_rate < 1.0:
        raise ValueError("y must contain both classes")

    def gap(b: float) -> float:
        return float(expit(logit + b).mean() - base_rate)

    return float(brentq(gap, -SHIFT_BRACKET, SHIFT_BRACKET, xtol=1e-12))


def fit_platt(y, logit) -> dict:
    """Platt scaling: p = sigmoid(slope * logit + intercept), fitted unpenalized."""
    intercept, slope = _fit_logit_on_score(y, logit)
    return {"method": "platt", "slope": slope, "intercept": intercept}


def apply_calibration(logit, params: dict) -> np.ndarray:
    """Calibrated default probabilities from raw logits."""
    logit = np.asarray(logit, dtype=float)
    method = params.get("method")
    if method == "none":
        return expit(logit)
    if method == "intercept_shift":
        return expit(logit + params["shift"])
    if method == "platt":
        return expit(params["slope"] * logit + params["intercept"])
    raise ValueError(f"unknown calibration method {method!r}; expected one of {METHODS}")


def calibration_summary(y, prob, n_bins: int = 10) -> pd.DataFrame:
    """Predicted and observed rate per quantile bucket, using the eval_diagnostics helpers."""
    prob = np.asarray(prob, dtype=float)
    return calibration_table(y, prob, calibration_edges(prob, n_bins))
