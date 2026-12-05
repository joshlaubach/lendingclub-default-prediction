import numpy as np
import pandas as pd

from src.fairness.disparate_impact import (
    approval_decision,
    assign_home_ownership_group,
    assign_region,
    group_summary,
)
from src.fairness.fairness_diagnostics import bootstrap_group_summary, rate_sweep, summarize_group_bootstrap


def biased_frame(n=6000, seed=0):
    """Group B has both a higher score (so it's approved less) and a higher true default rate."""
    rng = np.random.default_rng(seed)
    group = rng.choice(["A", "B"], n, p=[0.5, 0.5])
    is_b = group == "B"
    score = np.clip(0.15 + 0.15 * is_b + 0.05 * rng.normal(size=n), 0, 1)
    target = rng.binomial(1, np.clip(0.10 + 0.10 * is_b, 0, 1))
    return score, target, group


def test_assign_region_maps_every_state_and_falls_back_to_unknown():
    regions = assign_region(pd.Series(["CA", "NY", "ZZ"]))
    assert list(regions) == ["West", "Northeast", "Unknown"]


def test_assign_home_ownership_group_combines_own_and_mortgage():
    groups = assign_home_ownership_group(pd.Series(["RENT", "OWN", "MORTGAGE", "ANY"]))
    assert list(groups) == ["RENT", "OWN_OR_MORTGAGE", "OWN_OR_MORTGAGE", "OTHER"]


def test_approval_decision_approves_at_or_below_the_threshold():
    approved = approval_decision(np.array([0.1, 0.2, 0.3]), threshold=0.2)
    assert list(approved) == [True, True, False]


def test_group_summary_accepts_plain_arrays_not_just_series():
    score, target, group = biased_frame(n=500)
    approved = approval_decision(score, np.median(score))
    a = group_summary(approved, target, group)
    b = group_summary(pd.Series(approved), pd.Series(target), pd.Series(group))
    pd.testing.assert_frame_equal(a, b)


def test_group_summary_flags_the_lower_approval_group():
    score, target, group = biased_frame()
    approved = approval_decision(score, np.median(score))
    summary = group_summary(approved, target, group).set_index("group")
    assert summary.loc["B", "approval_rate"] < summary.loc["A", "approval_rate"]
    assert summary.loc["A", "adverse_impact_ratio"] == 1.0


def test_bootstrap_group_summary_has_one_row_per_resample_per_group():
    score, target, group = biased_frame(n=1000)
    approved = approval_decision(score, np.median(score))
    draws = bootstrap_group_summary(approved, target, group, n_bootstrap=25, seed=1)
    assert len(draws) == 25 * 2
    assert (draws.groupby("resample").size() == 2).all()


def test_summarize_group_bootstrap_intervals_contain_the_point_estimate():
    score, target, group = biased_frame()
    approved = approval_decision(score, np.median(score))
    point = group_summary(approved, target, group)
    draws = bootstrap_group_summary(approved, target, group, n_bootstrap=200, seed=1)
    summary = summarize_group_bootstrap(point, draws, confidence=0.95)
    for metric in ["approval_rate", "adverse_impact_ratio", "observed_default_rate"]:
        assert (summary[f"{metric}_ci_low"] <= summary[metric]).all()
        assert (summary[metric] <= summary[f"{metric}_ci_high"]).all()


def test_rate_sweep_returns_one_row_per_rate_and_group():
    score, target, group = biased_frame(n=1000)
    curve = rate_sweep(score, target, group, [0.3, 0.5, 0.7], n_bootstrap=25, seed=1, confidence=0.95)
    assert len(curve) == 3 * 2
    assert set(curve["approval_rate_target"]) == {0.3, 0.5, 0.7}


def test_rate_sweep_thresholds_are_fixed_so_approval_rate_tracks_the_target():
    score, target, group = biased_frame(n=4000)
    curve = rate_sweep(score, target, group, [0.3, 0.7], n_bootstrap=10, seed=1, confidence=0.95)
    overall = curve.groupby("approval_rate_target").apply(
        lambda g: np.average(g["approval_rate"], weights=g["n"]), include_groups=False
    )
    assert abs(overall.loc[0.3] - 0.3) < 0.02
    assert abs(overall.loc[0.7] - 0.7) < 0.02


def _with_tiny_group():
    """Two large groups (A approved 80%, B 60%) plus a 2-loan group whose loans are both approved."""
    approved = np.r_[np.repeat([True, False], [800, 200]), np.repeat([True, False], [600, 400]), [True, True]]
    target = np.zeros(len(approved), dtype=int)
    group = np.r_[["A"] * 1000, ["B"] * 1000, ["TINY"] * 2]
    return approved, target, group


def test_a_tiny_group_becomes_the_reference_without_a_floor():
    approved, target, group = _with_tiny_group()
    s = group_summary(approved, target, group).set_index("group")
    assert s.loc["A", "adverse_impact_ratio"] == 0.8


def test_min_reference_n_keeps_tiny_groups_out_of_the_reference():
    approved, target, group = _with_tiny_group()
    s = group_summary(approved, target, group, min_reference_n=100).set_index("group")
    assert s.loc["A", "adverse_impact_ratio"] == 1.0
    assert np.isclose(s.loc["B", "adverse_impact_ratio"], 0.75)
    assert bool(s.loc["TINY", "small_group"]) and not bool(s.loc["TINY", "flagged"])


def test_bootstrap_interval_contains_the_point_ratio_with_a_floor():
    approved, target, group = _with_tiny_group()
    point = group_summary(approved, target, group, min_reference_n=100)
    draws = bootstrap_group_summary(approved, target, group, 200, 0, min_reference_n=100)
    s = summarize_group_bootstrap(point, draws, 0.95).set_index("group")
    assert s.loc["B", "adverse_impact_ratio_ci_low"] < 0.75 < s.loc["B", "adverse_impact_ratio_ci_high"]
    assert s.loc["B", "adverse_impact_ratio_ci_low"] > 0.65
