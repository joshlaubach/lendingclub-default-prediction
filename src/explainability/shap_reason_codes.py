"""SHAP-based reason codes for adverse action notices (ECOA compliance).

For LR, SHAP values on WOE inputs are exact (LinearExplainer) and align
directly with the fitted coefficients. For GBM, SHAP (TreeExplainer) gives a
local, non-linear feature-importance decomposition. It is an approximation of
"why this prediction", not an exact accounting, which is itself part of why
GBM isn't the deployment candidate.
"""

from __future__ import annotations

import re

import pandas as pd
import shap

from src.models.train_gbm import prepare_features

# Short, borrower-facing descriptions. Strip the _woe suffix before lookup.
FEATURE_LABELS = {
    "loan_amnt": "loan amount requested",
    "funded_amnt": "amount funded",
    "int_rate": "interest rate assigned",
    "annual_inc": "annual income",
    "dti": "debt-to-income ratio",
    "fico_range_low": "credit score",
    "fico_range_high": "credit score",
    "revol_util": "revolving credit utilization",
    "tot_cur_bal": "total current balance across accounts",
    "total_rev_hi_lim": "total revolving credit limit",
    "acc_open_past_24mths": "number of accounts opened in the last 24 months",
    "avg_cur_bal": "average balance across accounts",
    "bc_open_to_buy": "available bankcard credit",
    "bc_util": "bankcard utilization",
    "mo_sin_rcnt_rev_tl_op": "time since most recent revolving account opened",
    "mo_sin_rcnt_tl": "time since most recent account opened",
    "mort_acc": "number of mortgage accounts",
    "mths_since_recent_bc": "time since most recent bankcard account",
    "mths_since_recent_inq": "time since most recent credit inquiry",
    "num_actv_rev_tl": "number of active revolving accounts",
    "num_rev_tl_bal_gt_0": "number of revolving accounts with a balance",
    "num_tl_op_past_12m": "number of accounts opened in the last 12 months",
    "percent_bc_gt_75": "share of bankcards over 75% utilization",
    "tot_hi_cred_lim": "total high credit limit",
    "total_bc_limit": "total bankcard credit limit",
    "term": "loan term",
    "grade": "credit grade",
    "sub_grade": "credit sub-grade",
    "verification_status": "income verification status",
    "home_ownership": "home ownership status",
    "inq_last_6mths": "number of credit inquiries in the last 6 months",
    "mo_sin_old_rev_tl_op": "age of the oldest revolving account",
    "fico_score": "credit score",
    "credit_history_months": "length of credit history",
    "purpose": "stated loan purpose",
    "emp_length": "length of employment",
    "delinq_2yrs": "number of delinquencies in the last 2 years",
}


def _clean_feature_name(col: str) -> str:
    return re.sub(r"_woe$", "", col)


def label_for(col: str) -> str:
    return FEATURE_LABELS.get(_clean_feature_name(col), _clean_feature_name(col).replace("_", " "))


def explain_lr(lr_result: dict, background_df: pd.DataFrame, X: pd.DataFrame) -> shap.Explanation:
    """SHAP is exact for a linear model. `LinearExplainer` wraps `background_df` in an
    `Independent` masker, which silently subsamples to 100 rows unless told otherwise, so
    `max_samples` is set explicitly to use every row that was passed in.
    """
    feature_cols = lr_result["feature_columns"]
    masker = shap.maskers.Independent(background_df[feature_cols], max_samples=len(background_df))
    explainer = shap.LinearExplainer(lr_result["model"], masker)
    return explainer(X[feature_cols])


def explain_gbm(gbm_result: dict, df_raw: pd.DataFrame) -> shap.Explanation:
    X = prepare_features(df_raw, gbm_result["numeric_cols"], gbm_result["categorical_cols"])
    explainer = shap.TreeExplainer(gbm_result["model"])
    return explainer(X)


def top_reason_codes(shap_row, feature_names: list[str], n: int = 5) -> list[dict]:
    """Top n *distinct-label* features pushing this prediction toward higher
    default risk (positive SHAP value), sorted by contribution size.

    Deduplicated by label (not just column name). fico_range_low and
    fico_range_high both describe "credit score", and an adverse action
    notice should not list the same reason twice."""
    pairs = sorted(zip(feature_names, shap_row), key=lambda p: p[1], reverse=True)
    reasons: list[dict] = []
    seen_labels: set[str] = set()
    for f, v in pairs:
        if v <= 0 or len(reasons) >= n:
            break
        label = label_for(f)
        if label in seen_labels:
            continue
        seen_labels.add(label)
        reasons.append({"feature": f, "label": label, "shap_value": float(v)})
    return reasons


def reason_code_sentence(loan_id, predicted_pd: float, reasons: list[dict]) -> str:
    if not reasons:
        return f"Loan {loan_id}: predicted default probability {predicted_pd:.1%}. No single factor stood out as a risk driver."
    reason_text = "; ".join(f"({i + 1}) {r['label']}" for i, r in enumerate(reasons))
    return f"Loan {loan_id}: predicted default probability {predicted_pd:.1%}. Top reason codes: {reason_text}."
