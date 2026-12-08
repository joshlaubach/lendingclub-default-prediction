import numpy as np
import pandas as pd
import pytest

from src.monitoring.psi import compute_psi, psi_bins, psi_report


def test_psi_rejects_a_constant_reference():
    with pytest.raises(ValueError, match="two distinct values"):
        compute_psi(pd.Series(np.ones(100)), pd.Series([1.0] * 50 + [0.0] * 50))


def test_psi_rejects_empty_scores():
    with pytest.raises(ValueError, match="at least one"):
        compute_psi(pd.Series([0.1, 0.2, 0.3]), pd.Series([], dtype=float))


def test_psi_is_zero_for_identical_distributions():
    rng = np.random.default_rng(0)
    scores = pd.Series(rng.uniform(0, 1, 1000))
    assert compute_psi(scores, scores) == 0.0


def test_psi_increases_with_distribution_shift():
    rng = np.random.default_rng(1)
    reference = pd.Series(rng.uniform(0, 1, 2000))
    mild_shift = pd.Series(rng.uniform(0, 1, 2000) * 0.9 + 0.05)
    large_shift = pd.Series(rng.uniform(0.5, 1, 2000))

    psi_mild = compute_psi(reference, mild_shift)
    psi_large = compute_psi(reference, large_shift)

    assert psi_mild >= 0
    assert psi_large > psi_mild


def test_psi_report_flags_alert_above_threshold(config):
    rng = np.random.default_rng(2)
    reference = pd.Series(rng.uniform(0, 1, 2000))
    drifted = pd.Series(rng.uniform(0.7, 1, 2000))  # far outside the reference range

    report = psi_report(reference, drifted, config)
    assert report["psi"] > config["monitoring"]["psi_alert_threshold"]
    assert report["alert"] is True

    report_same = psi_report(reference, reference, config)
    assert report_same["alert"] is False


def test_psi_bins_ref_pct_sums_to_one_and_matches_compute_psi():
    rng = np.random.default_rng(3)
    reference = pd.Series(rng.uniform(0, 1, 2000))
    new = pd.Series(rng.uniform(0.3, 1, 2000))
    bins = psi_bins(reference, new, n_bins=10)
    assert np.isclose(bins["ref_pct"].sum(), 1.0, atol=1e-3)
    assert np.isclose(bins["new_pct"].sum(), 1.0, atol=1e-3)
    assert np.isclose(bins["psi_contribution"].sum(), compute_psi(reference, new, n_bins=10))
