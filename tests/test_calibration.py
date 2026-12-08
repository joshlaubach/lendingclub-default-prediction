import numpy as np
import pytest
from scipy.special import expit

from src.models.calibration import (
    apply_calibration, calibration_slope_intercept, calibration_summary, fit_intercept_shift, fit_platt,
)


def simulate(n=20000, true_slope=1.0, true_intercept=0.0, seed=0):
    rng = np.random.default_rng(seed)
    logit = rng.normal(-2.0, 1.0, n)
    y = rng.binomial(1, expit(true_slope * logit + true_intercept))
    return y, logit


def test_slope_and_intercept_recover_a_calibrated_model():
    y, logit = simulate()
    out = calibration_slope_intercept(y, logit)
    assert out["slope"] == pytest.approx(1.0, abs=0.08)
    assert out["intercept"] == pytest.approx(0.0, abs=0.15)


def test_slope_above_one_when_predictions_are_too_compressed():
    y, logit = simulate(true_slope=1.4)
    assert calibration_slope_intercept(y, logit)["slope"] == pytest.approx(1.4, abs=0.1)


def test_slope_rejects_single_class_outcome():
    with pytest.raises(ValueError):
        calibration_slope_intercept(np.zeros(10), np.arange(10.0))


def test_slope_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        calibration_slope_intercept(np.array([0, 1, 0]), np.array([0.1, 0.2]))


def test_intercept_shift_makes_mean_prediction_equal_the_base_rate():
    y, logit = simulate(true_intercept=0.6)
    shift = fit_intercept_shift(y, logit)
    assert expit(logit + shift).mean() == pytest.approx(y.mean(), abs=1e-9)
    assert shift > 0


def test_intercept_shift_is_near_zero_for_a_calibrated_model():
    y, logit = simulate()
    assert abs(fit_intercept_shift(y, logit)) < 0.1


def test_intercept_shift_rejects_all_one_class():
    with pytest.raises(ValueError):
        fit_intercept_shift(np.ones(5), np.zeros(5))


def test_platt_recovers_the_generating_slope_and_intercept():
    y, logit = simulate(true_slope=1.3, true_intercept=0.4)
    params = fit_platt(y, logit)
    assert params["method"] == "platt"
    assert params["slope"] == pytest.approx(1.3, abs=0.1)
    assert params["intercept"] == pytest.approx(0.4, abs=0.2)


def test_apply_calibration_none_is_the_sigmoid():
    logit = np.array([-3.0, 0.0, 2.0])
    np.testing.assert_allclose(apply_calibration(logit, {"method": "none"}), expit(logit))


def test_apply_calibration_intercept_shift_adds_the_shift():
    logit = np.array([-1.0, 1.0])
    out = apply_calibration(logit, {"method": "intercept_shift", "shift": 0.5})
    np.testing.assert_allclose(out, expit(logit + 0.5))


def test_apply_calibration_platt_scales_then_shifts():
    logit = np.array([-1.0, 1.0])
    out = apply_calibration(logit, {"method": "platt", "slope": 2.0, "intercept": -0.5})
    np.testing.assert_allclose(out, expit(2.0 * logit - 0.5))


def test_apply_calibration_rejects_unknown_method():
    with pytest.raises(ValueError):
        apply_calibration(np.zeros(2), {"method": "isotonic"})


def test_calibration_summary_has_one_row_per_bucket_and_covers_all_rows():
    y, logit = simulate(n=5000)
    table = calibration_summary(y, expit(logit), n_bins=5)
    assert len(table) == 5
    assert table["n"].sum() == 5000
    assert np.corrcoef(table["predicted_rate"], table["observed_rate"])[0, 1] > 0.95
