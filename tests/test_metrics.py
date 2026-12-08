import numpy as np
import pytest

from src.models.metrics import pd_to_logit, score_metrics


def _calibrated(n=20000, seed=0):
    rng = np.random.default_rng(seed)
    logit = rng.normal(-2, 1, n)
    pred = 1 / (1 + np.exp(-logit))
    y = (rng.random(n) < pred).astype(int)
    return y, pred


def test_well_calibrated_scores_have_slope_near_one():
    y, pred = _calibrated()
    m = score_metrics(y, pred)
    assert m["calibration_slope"] == pytest.approx(1.0, abs=0.1)
    assert m["calibration_intercept"] == pytest.approx(0.0, abs=0.1)
    assert abs(m["calibration_in_the_large"]) < 0.01


def test_understated_risk_gives_negative_calibration_in_the_large():
    y, pred = _calibrated()
    m = score_metrics(y, pred * 0.7)
    assert m["calibration_in_the_large"] < 0
    assert m["roc_auc"] == pytest.approx(score_metrics(y, pred)["roc_auc"])


def test_metric_keys_and_ranges():
    y, pred = _calibrated(2000, 1)
    m = score_metrics(y, pred)
    assert set(m) == {
        "n", "observed_rate", "mean_pred", "calibration_in_the_large", "roc_auc", "pr_auc",
        "ks", "brier", "log_loss", "calibration_slope", "calibration_intercept",
    }
    assert 0.5 < m["roc_auc"] < 1 and 0 < m["pr_auc"] < 1 and m["n"] == 2000


def test_extreme_predictions_do_not_produce_infinite_log_loss():
    y = np.array([0, 1, 0, 1])
    m = score_metrics(y, np.array([0.0, 1.0, 0.2, 0.7]))
    assert np.isfinite(m["log_loss"])
    assert np.all(np.isfinite(pd_to_logit([0.0, 1.0])))


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        score_metrics([0, 1], [0.5])
