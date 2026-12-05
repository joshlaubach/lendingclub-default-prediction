"""Bootstrap diagnostics around the disparate-impact screen (Notebook 09).

The screen itself (`group_summary`, `approval_decision`) is in `disparate_impact.py`. This
module adds intervals to it: a bootstrap of the group summary at a fixed approval rate, and
a sweep across a grid of approval rates for the threshold-sensitivity check.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.fairness.disparate_impact import approval_decision, group_summary

METRICS = ["approval_rate", "adverse_impact_ratio", "observed_default_rate"]


def bootstrap_group_summary(
    approved, target, group, n_bootstrap: int, seed: int, min_reference_n: int = 0
) -> pd.DataFrame:
    """`group_summary` recomputed in each of `n_bootstrap` resamples of the rows.

    `approved` is fixed per row before resampling (it comes from a threshold already applied
    to the full sample), so a resample only varies which rows are drawn, not the policy.
    `min_reference_n` is passed to `group_summary` (see there).
    """
    approved, target, group = np.asarray(approved), np.asarray(target), np.asarray(group)
    rng = np.random.default_rng(seed)
    n = len(target)
    rows = []
    for b in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        summary = group_summary(approved[idx], target[idx], group[idx], min_reference_n)
        summary["resample"] = b
        rows.append(summary)
    return pd.concat(rows, ignore_index=True)


def summarize_group_bootstrap(point: pd.DataFrame, draws: pd.DataFrame, confidence: float) -> pd.DataFrame:
    """Point `group_summary` with a percentile interval on each metric in `METRICS`.

    Percentiles are taken over the non-NaN draws (a resample can have no eligible reference
    group). Where the point estimate is NaN, its interval is NaN.
    """
    alpha = (1 - confidence) / 2
    out = point.set_index("group").copy()
    for metric in METRICS:
        g = draws.groupby("group")[metric]
        undefined = out[metric].isna()
        out[f"{metric}_ci_low"] = g.quantile(alpha).where(~undefined)
        out[f"{metric}_ci_high"] = g.quantile(1 - alpha).where(~undefined)
    return out.reset_index()


def rate_sweep(
    scores, target, group, approval_rates, n_bootstrap: int, seed: int, confidence: float,
    min_reference_n: int = 0,
) -> pd.DataFrame:
    """Bootstrapped group summary at every approval rate in `approval_rates`.

    Each rate's threshold is the quantile of `scores` at that rate, fixed once (the same
    choice Notebook 8 makes for its calibration buckets), and every resample of that rate
    reuses the same fixed threshold. Returns one row per (approval rate, group).
    `min_reference_n` is passed to `group_summary` (see there).
    """
    scores = np.asarray(scores)
    rows = []
    for rate in approval_rates:
        threshold = np.quantile(scores, rate)
        approved = approval_decision(scores, threshold)
        point = group_summary(approved, target, group, min_reference_n)
        draws = bootstrap_group_summary(approved, target, group, n_bootstrap, seed, min_reference_n)
        summary = summarize_group_bootstrap(point, draws, confidence)
        summary.insert(0, "approval_rate_target", rate)
        rows.append(summary)
    return pd.concat(rows, ignore_index=True)
