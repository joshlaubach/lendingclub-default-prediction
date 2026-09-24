import numpy as np
import pandas as pd

from src.models.eval_diagnostics import (
    bootstrap_calibration,
    bootstrap_draws,
    calibration_edges,
    calibration_table,
    paired_differences,
    point_metrics,
    summarize_calibration,
    summarize_metrics,
)
from src.models.evaluate import compute_ks


def scored_frame(n=4000, seed=0):
    """A weak model (`score_a`) and a stronger, better-separated one (`score_b`)."""
    rng = np.random.default_rng(seed)
    y = rng.binomial(1, 0.2, n)
    score_a = np.clip(0.2 + 0.05 * rng.normal(size=n) + 0.02 * y, 0, 1)
    score_b = np.clip(0.1 + 0.05 * rng.normal(size=n) + 0.5 * y, 0, 1)
    return y, score_a, score_b


def test_compute_ks_accepts_a_plain_array_not_just_a_series():
    y = np.array([0, 0, 1, 1])
    score = np.array([0.1, 0.2, 0.8, 0.9])
    assert compute_ks(y, score) == compute_ks(pd.Series(y), score)


def test_point_metrics_ranks_the_better_separated_model_higher_on_auc_and_ks():
    y, score_a, score_b = scored_frame()
    point = point_metrics(y, {"a": score_a, "b": score_b})
    assert point.loc["b", "auc"] > point.loc["a", "auc"]
    assert point.loc["b", "ks"] > point.loc["a", "ks"]


def test_bootstrap_draws_pairs_models_within_a_resample():
    y, score_a, score_b = scored_frame(n=500)
    draws = bootstrap_draws(y, {"a": score_a, "b": score_b}, n_bootstrap=20, seed=1)
    assert len(draws) == 20 * 2
    assert set(draws["model"]) == {"a", "b"}
    # Every resample has exactly one row per model, so the pairing is well defined.
    assert (draws.groupby("resample").size() == 2).all()


def test_summarize_metrics_intervals_contain_the_point_estimate():
    y, score_a, score_b = scored_frame()
    point = point_metrics(y, {"a": score_a, "b": score_b})
    draws = bootstrap_draws(y, {"a": score_a, "b": score_b}, n_bootstrap=200, seed=1)
    summary = summarize_metrics(point, draws, confidence=0.95)
    assert (summary["ci_low"] <= summary["estimate"]).all()
    assert (summary["estimate"] <= summary["ci_high"]).all()


def test_paired_differences_of_a_model_against_itself_is_centered_at_zero():
    y, score_a, _ = scored_frame()
    point = point_metrics(y, {"a": score_a})
    draws = bootstrap_draws(y, {"a": score_a}, n_bootstrap=200, seed=1)
    diff = paired_differences(point, draws, model="a", baseline="a", confidence=0.95)
    assert (diff["estimate"] == 0).all()
    assert (diff["ci_low"] <= 0).all()
    assert (diff["ci_high"] >= 0).all()


def test_paired_differences_favors_the_better_model_with_an_interval_above_zero():
    y, score_a, score_b = scored_frame()
    point = point_metrics(y, {"a": score_a, "b": score_b})
    draws = bootstrap_draws(y, {"a": score_a, "b": score_b}, n_bootstrap=200, seed=1)
    diff = paired_differences(point, draws, model="b", baseline="a", confidence=0.95)
    auc_row = diff[diff["metric"] == "auc"].iloc[0]
    assert auc_row["ci_low"] > 0


def test_calibration_edges_are_fixed_and_reused_by_the_bootstrap():
    y, _, score_b = scored_frame()
    edges = calibration_edges(score_b, n_bins=10)
    point = calibration_table(y, score_b, edges)
    draws = bootstrap_calibration(y, score_b, edges, n_bootstrap=30, seed=1)
    # Every resample groups into the same fixed buckets, not a re-quantized set.
    assert set(draws["bucket"].unique()) <= set(point["bucket"].unique())


def test_summarize_calibration_intervals_contain_the_point_estimate():
    y, _, score_b = scored_frame()
    edges = calibration_edges(score_b, n_bins=10)
    point = calibration_table(y, score_b, edges)
    draws = bootstrap_calibration(y, score_b, edges, n_bootstrap=200, seed=1)
    summary = summarize_calibration(point, draws, confidence=0.95)
    assert (summary["observed_low"] <= summary["observed_rate"]).all()
    assert (summary["observed_rate"] <= summary["observed_high"]).all()
