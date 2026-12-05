"""One row of discrimination and calibration metrics for a vector of predicted PDs.

Used by model selection (validation) and the final test evaluation, so both report the
same metrics computed the same way.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, log_loss

from src.models.calibration import calibration_slope_intercept
from src.models.evaluate import compute_auc, compute_brier, compute_ks

PD_CLIP = 1e-12


def pd_to_logit(pred) -> np.ndarray:
    """Log-odds of a PD vector, clipped away from 0 and 1."""
    p = np.clip(np.asarray(pred, dtype=float), PD_CLIP, 1 - PD_CLIP)
    return np.log(p / (1 - p))


def score_metrics(y, pred) -> dict[str, float]:
    """ROC-AUC, PR-AUC, KS, Brier, log loss and calibration of predicted PDs `pred`.

    calibration_in_the_large is mean predicted minus observed default rate (negative means
    risk is understated). The calibration slope and intercept come from regressing the
    outcome on the prediction's logit; slope 1 and intercept 0 is perfect calibration.
    """
    y = np.asarray(y, dtype=int)
    pred = np.asarray(pred, dtype=float)
    if y.shape != pred.shape:
        raise ValueError("y and pred must have the same shape")
    cal = calibration_slope_intercept(y, pd_to_logit(pred))
    return {
        "n": int(len(y)),
        "observed_rate": float(y.mean()),
        "mean_pred": float(pred.mean()),
        "calibration_in_the_large": float(pred.mean() - y.mean()),
        "roc_auc": compute_auc(y, pred),
        "pr_auc": float(average_precision_score(y, pred)),
        "ks": float(compute_ks(y, pred)),
        "brier": compute_brier(y, pred),
        "log_loss": float(log_loss(y, np.clip(pred, PD_CLIP, 1 - PD_CLIP), labels=[0, 1])),
        "calibration_slope": float(cal["slope"]),
        "calibration_intercept": float(cal["intercept"]),
    }
