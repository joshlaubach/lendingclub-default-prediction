"""Propensity-score matching mini-project: estimate the causal effect of high
DTI on default, as distinct from its raw correlation.

Scope is intentionally small (DX 702-level): a hand-rolled 1:1 nearest-neighbor
match on propensity score, not a dedicated causal-inference library. Covariate
imputation here is local to this module. It is not part of the general
pipeline's missing-value policy (see src/features/woe_binning.py, which treats
missingness as its own WOE bin instead).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors

COVARIATES = ["annual_inc", "emp_length_years", "fico_range_low", "term_months"]


def emp_length_to_years(series: pd.Series) -> pd.Series:
    mapping = {
        "< 1 year": 0,
        "1 year": 1,
        "2 years": 2,
        "3 years": 3,
        "4 years": 4,
        "5 years": 5,
        "6 years": 6,
        "7 years": 7,
        "8 years": 8,
        "9 years": 9,
        "10+ years": 10,
    }
    return series.map(mapping)


def term_to_months(series: pd.Series) -> pd.Series:
    return series.str.extract(r"(\d+)").astype(float)[0]


def prepare_covariates(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["annual_inc"] = df["annual_inc"]
    out["emp_length_years"] = emp_length_to_years(df["emp_length"])
    out["fico_range_low"] = df["fico_range_low"]
    out["term_months"] = term_to_months(df["term"])

    # Local median imputation, scoped to this mini-project's covariate set only.
    for col in COVARIATES:
        out[col] = out[col].fillna(out[col].median())
    return out


def define_treatment(df: pd.DataFrame) -> pd.Series:
    """High-DTI treatment: dti above the (train) median."""
    return (df["dti"] > df["dti"].median()).astype(int)


def fit_propensity_scores(covariates: pd.DataFrame, treatment: pd.Series) -> np.ndarray:
    model = LogisticRegression(max_iter=1000)
    model.fit(covariates, treatment)
    return model.predict_proba(covariates)[:, 1]


def match_nearest_neighbor(propensity: np.ndarray, treatment: pd.Series) -> pd.DataFrame:
    """1:1 nearest-neighbor match (with replacement) of treated to control units
    on propensity score. Returns a DataFrame of matched (treated_idx, control_idx,
    propensity_gap) rows, indexed positionally into the input arrays."""
    treated_idx = np.where(treatment.to_numpy() == 1)[0]
    control_idx = np.where(treatment.to_numpy() == 0)[0]

    nn = NearestNeighbors(n_neighbors=1)
    nn.fit(propensity[control_idx].reshape(-1, 1))
    distances, neighbors = nn.kneighbors(propensity[treated_idx].reshape(-1, 1))

    matched_control_idx = control_idx[neighbors.ravel()]
    return pd.DataFrame(
        {
            "treated_idx": treated_idx,
            "control_idx": matched_control_idx,
            "propensity_gap": distances.ravel(),
        }
    )


def compute_matched_ate(target: pd.Series, matches: pd.DataFrame) -> float:
    target_arr = target.to_numpy()
    treated_outcome = target_arr[matches["treated_idx"]]
    control_outcome = target_arr[matches["control_idx"]]
    return float(treated_outcome.mean() - control_outcome.mean())


def raw_group_difference(target: pd.Series, treatment: pd.Series) -> float:
    """Unmatched (raw correlational) difference in default rate, high-DTI vs low-DTI."""
    return float(target[treatment == 1].mean() - target[treatment == 0].mean())


# Matching each treated unit to a control estimates the effect on the treated (ATT), not
# the average effect over everyone (ATE). The original name is kept for existing callers.
compute_matched_att = compute_matched_ate


def standardized_mean_differences(covariates: pd.DataFrame, treatment: pd.Series,
                                  matches: pd.DataFrame) -> pd.DataFrame:
    """Covariate balance before and after matching, as standardized mean differences.

    Each difference is divided by the pooled standard deviation of the unmatched sample,
    so before and after are on the same scale. Controls matched more than once count each time.
    """
    x = covariates.to_numpy(dtype=float)
    t = treatment.to_numpy() == 1
    pooled_sd = np.sqrt((x[t].var(axis=0) + x[~t].var(axis=0)) / 2)
    before = (x[t].mean(axis=0) - x[~t].mean(axis=0)) / pooled_sd
    after = (x[matches["treated_idx"]].mean(axis=0) - x[matches["control_idx"]].mean(axis=0)) / pooled_sd
    return pd.DataFrame({"before": before, "after": after}, index=covariates.columns)
