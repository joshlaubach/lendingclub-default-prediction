import numpy as np
import pandas as pd

from src.causal.dti_effect import (
    e_value,
    e_value_for_interval,
    design_matrix,
    estimate_effects,
    fit_outcome_model,
    fit_spline,
)
from src.causal.propensity_matching import standardized_mean_differences


def _simulated_frame(n=20000, seed=0, slope=0.08):
    rng = np.random.default_rng(seed)
    income = np.exp(rng.normal(11, 0.5, n))
    dti = rng.uniform(0, 40, n)
    logit = -2.5 + slope * (dti - 20)
    default = (rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(float)
    return pd.DataFrame({"dti": dti, "annual_inc": income, "default": default})


def test_e_value_known_values():
    assert np.isclose(e_value(1.0), 1.0)
    assert np.isclose(e_value(2.0), 2 + np.sqrt(2))
    # A protective effect is treated as its reciprocal.
    assert np.isclose(e_value(0.5), e_value(2.0))


def test_e_value_for_interval_is_one_when_interval_crosses_null():
    point, bound = e_value_for_interval(1.2, 0.9, 1.5)
    assert bound == 1.0
    assert point > 1.0


def test_estimate_effects_recovers_the_sign_and_size_of_a_known_effect():
    frame = _simulated_frame()
    spline = fit_spline(frame["dti"], 5)
    center = float(np.log(frame["annual_inc"]).median())
    fitted = fit_outcome_model(frame, [], spline, center)
    est = estimate_effects(fitted, frame, [60000.0], 10, float(frame["dti"].max()))

    # A true log-odds slope of 0.08 per point gives 0.8 per 10 points.
    assert abs(est.loc[60000.0, "log_odds_change"] - 0.8) < 0.15
    assert est.loc[60000.0, "risk_difference"] > 0
    assert est.loc[60000.0, "risk_ratio"] > 1


def test_estimate_effects_ignores_borrowers_whose_raised_dti_leaves_the_data_range():
    frame = _simulated_frame(n=5000)
    spline = fit_spline(frame["dti"], 5)
    center = float(np.log(frame["annual_inc"]).median())
    fitted = fit_outcome_model(frame, [], spline, center)
    cap = float(frame["dti"].max())
    high = frame[frame["dti"] > cap - 10]
    assert len(high) > 0
    est_all = estimate_effects(fitted, frame, [60000.0], 10, cap)
    est_capped = estimate_effects(fitted, frame[frame["dti"] <= cap - 10], [60000.0], 10, cap)
    assert np.isclose(est_all.loc[60000.0, "risk_difference"], est_capped.loc[60000.0, "risk_difference"])


def test_standardized_mean_differences_shrink_when_controls_are_balanced():
    covariates = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0, 1.0, 2.0]})
    treatment = pd.Series([0, 0, 0, 1, 1, 1])
    # Every treated loan is matched to the control whose value equals the treated mean.
    matches = pd.DataFrame({"treated_idx": [3, 4, 5], "control_idx": [2, 2, 2]})
    smd = standardized_mean_differences(covariates, treatment, matches)

    assert smd.loc["x", "before"] > 1
    assert abs(smd.loc["x", "after"]) < 1e-9


def test_design_matrix_is_full_rank_so_the_unpenalized_fit_is_identified():
    frame = _simulated_frame(n=5000)
    spline = fit_spline(frame["dti"], 5)
    x = design_matrix(spline, frame["dti"].to_numpy(), np.log(frame["annual_inc"].to_numpy()), np.empty((len(frame), 0)))
    assert np.linalg.matrix_rank(x - x.mean(axis=0)) == x.shape[1]
