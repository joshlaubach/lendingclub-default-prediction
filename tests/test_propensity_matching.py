import numpy as np
import pandas as pd

from src.causal.propensity_matching import (
    compute_matched_ate,
    define_treatment,
    emp_length_to_years,
    fit_propensity_scores,
    match_nearest_neighbor,
    prepare_covariates,
    raw_group_difference,
)


def test_emp_length_to_years_maps_known_values():
    s = pd.Series(["< 1 year", "1 year", "10+ years", None])
    out = emp_length_to_years(s)
    assert out.tolist()[:3] == [0, 1, 10]
    assert pd.isna(out.iloc[3])


def test_define_treatment_splits_on_median():
    df = pd.DataFrame({"dti": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]})
    treatment = define_treatment(df)
    # Values strictly above the median are treated.
    assert treatment.sum() == (df["dti"] > df["dti"].median()).sum()


def test_prepare_covariates_has_no_nans():
    df = pd.DataFrame(
        {
            "annual_inc": [50000, np.nan, 60000],
            "emp_length": ["5 years", None, "10+ years"],
            "fico_range_low": [700, 680, np.nan],
            "term": [" 36 months", " 60 months", " 36 months"],
        }
    )
    covariates = prepare_covariates(df)
    assert covariates.isna().sum().sum() == 0
    assert covariates["term_months"].tolist() == [36.0, 60.0, 36.0]


def test_matched_ate_recovers_known_effect():
    """Construct a scenario with a known confound: annual_inc drives both
    dti and default, and after controlling for it (via matching), the
    remaining DTI effect should be smaller than the raw correlation -- the
    same qualitative result the notebook reports."""
    rng = np.random.default_rng(0)
    n = 4000
    income = rng.uniform(20000, 120000, n)
    # Higher income -> lower dti and lower default, independent of dti itself.
    dti = np.clip(40 - income / 4000 + rng.normal(0, 5, n), 1, 60)
    true_default_prob = np.clip(0.05 + (120000 - income) / 400000, 0.01, 0.6)
    target = rng.binomial(1, true_default_prob)

    df = pd.DataFrame(
        {
            "annual_inc": income,
            "dti": dti,
            "emp_length": "5 years",
            "fico_range_low": 700,
            "term": " 36 months",
        }
    )
    covariates = prepare_covariates(df)
    treatment = define_treatment(df)
    propensity = fit_propensity_scores(covariates, treatment)
    matches = match_nearest_neighbor(propensity, treatment)

    matched_ate = compute_matched_ate(pd.Series(target), matches)
    raw_diff = raw_group_difference(pd.Series(target), treatment)

    # The raw DTI/default correlation is confounded by income; matching on
    # income-derived covariates should shrink it, since DTI itself has no
    # independent effect on target in this synthetic setup.
    assert abs(matched_ate) < abs(raw_diff)
