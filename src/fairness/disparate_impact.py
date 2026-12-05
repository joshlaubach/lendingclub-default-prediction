"""Disparate impact analysis using addr_state (grouped into Census regions)
and home_ownership as fairness proxies.

"Approval" is a hypothetical policy for illustration (approve if predicted
PD is at or below the population median). This project has no real
underwriting threshold to draw on, since the raw data is already the
accepted-loan population. The point is to demonstrate the disparate-impact
methodology, not to certify a specific production cutoff.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Standard US Census Bureau region grouping.
REGION_MAP = {
    "CT": "Northeast", "ME": "Northeast", "MA": "Northeast", "NH": "Northeast",
    "RI": "Northeast", "VT": "Northeast", "NJ": "Northeast", "NY": "Northeast", "PA": "Northeast",
    "IL": "Midwest", "IN": "Midwest", "MI": "Midwest", "OH": "Midwest", "WI": "Midwest",
    "IA": "Midwest", "KS": "Midwest", "MN": "Midwest", "MO": "Midwest", "NE": "Midwest",
    "ND": "Midwest", "SD": "Midwest",
    "DE": "South", "FL": "South", "GA": "South", "MD": "South", "NC": "South", "SC": "South",
    "VA": "South", "DC": "South", "WV": "South", "AL": "South", "KY": "South", "MS": "South",
    "TN": "South", "AR": "South", "LA": "South", "OK": "South", "TX": "South",
    "AZ": "West", "CO": "West", "ID": "West", "MT": "West", "NV": "West", "NM": "West",
    "UT": "West", "WY": "West", "AK": "West", "CA": "West", "HI": "West", "OR": "West", "WA": "West",
}


def assign_region(addr_state: pd.Series) -> pd.Series:
    return addr_state.map(REGION_MAP).fillna("Unknown")


def assign_home_ownership_group(home_ownership: pd.Series) -> pd.Series:
    return home_ownership.map({"RENT": "RENT", "OWN": "OWN_OR_MORTGAGE", "MORTGAGE": "OWN_OR_MORTGAGE"}).fillna(
        "OTHER"
    )


def approval_decision(scores, threshold: float) -> pd.Series:
    return pd.Series(scores <= threshold)


def group_summary(approved, target, group, min_reference_n: int = 0) -> pd.DataFrame:
    """Per-group approval rate, adverse impact ratio, and observed default
    rate (the legitimate-risk-factor comparison point).

    The adverse impact ratio divides each group's approval rate by the highest approval rate
    among groups with at least `min_reference_n` rows. Without that floor, a group of two
    loans that are both approved becomes the reference and every other ratio collapses to its
    raw approval rate. Groups under the floor are still reported, with `small_group` set. If no
    group meets the floor there is no valid reference: the ratios are NaN, nothing is flagged,
    and `no_eligible_reference` is True on every row (it is False otherwise).

    `approved`, `target`, and `group` accept anything `np.asarray` handles (a Series or a
    plain array), so this also works on the arrays a bootstrap resample hands it.
    """
    df = pd.DataFrame({"approved": np.asarray(approved), "target": np.asarray(target), "group": np.asarray(group)})
    summary = df.groupby("group").agg(
        n=("approved", "size"),
        approval_rate=("approved", "mean"),
        observed_default_rate=("target", "mean"),
    )
    summary["small_group"] = summary["n"] < min_reference_n
    eligible = summary.loc[~summary["small_group"], "approval_rate"]
    no_reference = min_reference_n > 0 and eligible.empty
    if no_reference:
        logger.warning("no group has at least %d rows: adverse impact ratios are undefined", min_reference_n)
    max_approval = np.nan if no_reference else eligible.max()
    summary["no_eligible_reference"] = no_reference
    summary["adverse_impact_ratio"] = summary["approval_rate"] / max_approval
    summary["flagged"] = (summary["adverse_impact_ratio"] < 0.80) & ~summary["small_group"]
    return summary.reset_index().sort_values("adverse_impact_ratio")
