"""Report builders for the M2 selection run: calibration, incremental value, fairness, PSI.

Each builder takes validation arrays and the config and returns plain frames or dicts;
`src.pipeline.select` decides where they are written. Everything here reads the training
window and the 2015 validation split only. The test blocks are not used.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.fairness.disparate_impact import assign_home_ownership_group, assign_region
from src.fairness.fairness_diagnostics import rate_sweep
from src.models.calibration import apply_calibration, calibration_summary, fit_intercept_shift, fit_platt
from src.models.evaluate import compute_auc
from src.models.incremental import nested_lr_test, out_of_sample_combination, paired_auc_difference
from src.models.metrics import score_metrics
from src.monitoring.psi import compute_psi

logger = logging.getLogger(__name__)

NONE_CALIBRATION = {"method": "none"}


def _month_mask(issued: pd.Series, months: list[str]) -> pd.Series:
    """Rows issued from the first month to the last month, both inclusive."""
    start = pd.Timestamp(months[0] + "-01")
    end = pd.Timestamp(months[1] + "-01") + pd.offsets.MonthBegin(1)
    return (issued >= start) & (issued < end)


def validation_halves(val: pd.DataFrame, config: dict) -> tuple[np.ndarray, np.ndarray]:
    """Boolean masks of the validation fit half and eval half (inclusive month ranges)."""
    sel = config["model_selection"]
    fit = _month_mask(val["issue_d_parsed"], sel["validation_fit_months"]).to_numpy()
    held = _month_mask(val["issue_d_parsed"], sel["validation_eval_months"]).to_numpy()
    if (fit & held).any():
        raise ValueError("the validation fit and eval months overlap")
    for label, mask in (("fit", fit), ("eval", held)):
        if len(np.unique(val["target"].to_numpy()[mask])) < 2:
            raise ValueError(f"the validation {label} half needs both classes")
    return fit, held


def choose_calibration(log_losses: dict[str, float], order: list[str], tolerance: float) -> tuple[str, str]:
    """Walk `order`; a later method replaces the current choice only if its log loss is
    lower than the current choice's by more than `tolerance`. Ties keep the earlier one."""
    if not order:
        raise ValueError("order must name at least one calibration method")
    missing = [m for m in order if m not in log_losses]
    if missing:
        raise KeyError(f"no log loss for methods: {missing}")
    current = order[0]
    for method in order[1:]:
        if log_losses[current] - log_losses[method] > tolerance:
            current = method
    if current == order[0]:
        return current, f"no later method lowered log loss by more than {tolerance:g}"
    gain = log_losses[order[0]] - log_losses[current]
    return current, f"{current} lowers log loss by {gain:.6f} against {order[0]} (tolerance {tolerance:g})"


def _calibration_params(y_fit, logit_fit, methods: list[str]) -> dict[str, dict]:
    """Calibrator parameters fitted on the fit half, for each configured method."""
    fitters = {
        "none": lambda: NONE_CALIBRATION,
        "intercept_shift": lambda: {"method": "intercept_shift", "shift": fit_intercept_shift(y_fit, logit_fit)},
        "platt": lambda: fit_platt(y_fit, logit_fit),
    }
    unknown = [m for m in methods if m not in fitters]
    if unknown:
        raise ValueError(f"unknown calibration methods: {unknown}")
    return {m: fitters[m]() for m in methods}


def calibration_choice(name: str, y_fit, logit_fit, y_eval, logit_eval, config: dict) -> dict:
    """Fit each calibrator on the fit half, score the eval half, and choose by log loss.

    Returns `rows` (one per method, eval-half metrics and a chosen flag), `deciles` (the
    chosen method's calibration table on the eval half), `method` and `reason`.
    """
    sel = config["model_selection"]
    methods = list(sel["calibration_methods"])
    params = _calibration_params(y_fit, logit_fit, methods)
    probs = {m: apply_calibration(logit_eval, params[m]) for m in methods}
    metrics = {m: score_metrics(y_eval, probs[m]) for m in methods}
    chosen, reason = choose_calibration(
        {m: metrics[m]["log_loss"] for m in methods}, methods, float(sel["calibration_tolerance"])
    )
    rows = pd.DataFrame([
        {"candidate": name, "method": m, **metrics[m], "chosen": m == chosen, "reason": reason if m == chosen else ""}
        for m in methods
    ])
    bins = int(config["evaluation"]["calibration_bins"])
    deciles = calibration_summary(y_eval, probs[chosen], bins).assign(candidate=name, method=chosen)
    return {"rows": rows, "deciles": deciles, "method": chosen, "reason": reason, "params": params[chosen]}


def _dummies(frame: pd.DataFrame, column: str, columns: list[str] | None = None) -> pd.DataFrame:
    """One-hot indicators of `column`, dropping the first level; aligned to `columns` if given.

    Levels missing from `columns` are dropped, so a level unseen in the fit half is all zeros.
    """
    dummies = pd.get_dummies(frame[column], drop_first=True, dtype=float)
    dummies.columns = [f"{column}_{c}" for c in dummies.columns]
    if columns is not None:
        dummies = dummies.reindex(columns=columns, fill_value=0.0)
    return dummies.reset_index(drop=True)


def incremental_value(name: str, val: pd.DataFrame, logit, fit_mask, eval_mask, config: dict) -> dict:
    """ADR-001: does the candidate's logit add to one-hot sub_grade? One summary row.

    In sample: likelihood-ratio test on all of validation. Out of sample: both combiners are
    fitted on the fit half, scored on the eval half, with a paired bootstrap of the AUC gain.
    """
    sel = config["model_selection"]
    base_col = sel["incremental_base_column"]
    logit = np.asarray(logit, dtype=float)
    y = val["target"].to_numpy()

    nested = nested_lr_test(y, _dummies(val, base_col), logit)

    fit_base = _dummies(val[fit_mask], base_col)
    eval_base = _dummies(val[eval_mask], base_col, list(fit_base.columns))
    fit_frame = fit_base.assign(target=y[fit_mask], logit=logit[fit_mask])
    eval_frame = eval_base.assign(target=y[eval_mask], logit=logit[eval_mask])
    oos = out_of_sample_combination(fit_frame, eval_frame, list(fit_base.columns), "logit")
    diff = paired_auc_difference(
        y[eval_mask], oos["combined_pred"], oos["base_pred"],
        sel["n_bootstrap"], sel["seed"], sel["confidence"],
    )
    return {
        "candidate": name, "base": base_col, "n_validation": len(y),
        "n_fit": int(fit_mask.sum()), "n_eval": int(eval_mask.sum()),
        "lr_statistic": nested["lr_statistic"], "lr_df": nested["df"], "lr_p_value": nested["p_value"],
        "llf_base": nested["llf_base"], "llf_full": nested["llf_full"],
        "eval_auc_candidate": compute_auc(y[eval_mask], logit[eval_mask]),
        "eval_auc_base": oos["auc_base"], "eval_auc_combined": oos["auc_combined"],
        "eval_auc_gain": oos["auc_gain"], "gain_ci_low": diff["ci_low"], "gain_ci_high": diff["ci_high"],
        "confidence": diff["confidence"],
    }


def _group_series(val: pd.DataFrame) -> dict[str, pd.Series]:
    return {
        "home_ownership_group": assign_home_ownership_group(val["home_ownership"]),
        "region": assign_region(val["addr_state"]),
    }


def subgroup_auc(name: str, y, pred, groups: dict[str, pd.Series]) -> pd.DataFrame:
    """AUC of `pred` within each group of each group type (NaN when a group has one class)."""
    y = np.asarray(y)
    pred = np.asarray(pred)
    rows = []
    for group_type, labels in groups.items():
        labels = np.asarray(labels)
        for group in sorted(set(labels)):
            m = labels == group
            both = len(np.unique(y[m])) == 2
            rows.append({
                "candidate": name, "group_type": group_type, "group": group, "n": int(m.sum()),
                "n_default": int(y[m].sum()),
                "auc": compute_auc(y[m], pred[m]) if both else float("nan"),
            })
    return pd.DataFrame(rows)


def fairness_tables(name: str, val: pd.DataFrame, pred, config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Approval-rate sweep with adverse impact ratios, and subgroup AUC, for one candidate.

    Lower predicted PD is approved first, so the threshold at rate r is the r-quantile of PD.
    """
    sel = config["model_selection"]
    groups = _group_series(val)
    sweeps = []
    for group_type, labels in groups.items():
        sweep = rate_sweep(
            pred, val["target"].to_numpy(), labels.to_numpy(), sel["fairness_approval_rates"],
            sel["n_bootstrap"], sel["seed"], sel["confidence"],
            min_reference_n=int(config["fairness"]["min_reference_group_n"]),
        )
        sweeps.append(sweep.assign(candidate=name, group_type=group_type))
    fairness = pd.concat(sweeps, ignore_index=True)
    first = ["candidate", "group_type", "group", "approval_rate_target"]
    fairness = fairness[first + [c for c in fairness.columns if c not in first]]
    return fairness, subgroup_auc(name, val["target"].to_numpy(), pred, groups)


def _psi_row(kind: str, name: str, reference: pd.Series, new: pd.Series, config: dict) -> dict:
    """PSI after dropping NaNs, with the missing share of each frame reported separately."""
    ref_clean, new_clean = reference.dropna(), new.dropna()
    alert = float(config["monitoring"]["psi_alert_threshold"])
    psi = float("nan")
    if len(ref_clean) and len(new_clean):
        psi = compute_psi(ref_clean, new_clean, int(config["monitoring"]["psi_bins"]))
    return {
        "kind": kind, "name": name, "psi": psi, "alert": bool(psi > alert) if psi == psi else False,
        "n_reference": len(ref_clean), "n_new": len(new_clean),
        "missing_share_reference": float(reference.isna().mean()),
        "missing_share_new": float(new.isna().mean()),
    }


def psi_table(
    score_pairs: dict[str, tuple[np.ndarray, np.ndarray]],
    train: pd.DataFrame,
    val: pd.DataFrame,
    input_columns: list[str],
    config: dict,
) -> pd.DataFrame:
    """PSI of each model's score (train window to validation) and of each numeric input.

    `score_pairs` maps a model name to (train-window PD, validation PD), both uncalibrated.
    """
    rows = [
        _psi_row("score", name, pd.Series(ref), pd.Series(new), config)
        for name, (ref, new) in score_pairs.items()
    ]
    rows += [_psi_row("input", col, train[col].astype(float), val[col].astype(float), config) for col in input_columns]
    logger.info("PSI computed for %d scores and %d inputs", len(score_pairs), len(input_columns))
    return pd.DataFrame(rows)
