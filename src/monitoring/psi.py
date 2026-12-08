"""Population Stability Index: are predicted-PD distributions drifting
between a reference population and new scoring data?
"""

from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-6


def psi_bins(reference_scores: pd.Series, new_scores: pd.Series, n_bins: int = 10) -> pd.DataFrame:
    """Per-bin reference share, new share, and each bin's contribution to PSI. Bins are
    the quantiles of `reference_scores`, so the reference population is even by
    construction and any imbalance shows up only in `new_pct`.

    Raises ValueError when either series is empty or the reference has a single value:
    there are then no quantile bins, and returning 0.0 would report a stable population.
    """
    if len(reference_scores) == 0 or len(new_scores) == 0:
        raise ValueError("PSI needs at least one reference score and one new score")
    edges = np.unique(np.quantile(reference_scores, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 2:
        raise ValueError("PSI needs a reference with at least two distinct values")
    edges[0], edges[-1] = -np.inf, np.inf

    ref_counts = pd.cut(reference_scores, bins=edges, include_lowest=True).value_counts(sort=False)
    new_counts = pd.cut(new_scores, bins=edges, include_lowest=True).value_counts(sort=False)

    ref_pct = (ref_counts + EPS) / (len(reference_scores) + EPS * len(ref_counts))
    new_pct = (new_counts + EPS) / (len(new_scores) + EPS * len(new_counts))

    psi_per_bin = (new_pct - ref_pct) * np.log(new_pct / ref_pct)
    return pd.DataFrame({"ref_pct": ref_pct, "new_pct": new_pct, "psi_contribution": psi_per_bin})


def compute_psi(reference_scores: pd.Series, new_scores: pd.Series, n_bins: int = 10) -> float:
    """PSI = sum((pct_new - pct_ref) * ln(pct_new / pct_ref)) over bins
    defined by reference_scores' quantiles. PSI > 0.25 signals drift worth
    a retraining review."""
    return float(psi_bins(reference_scores, new_scores, n_bins)["psi_contribution"].sum())


def psi_report(reference_scores: pd.Series, new_scores: pd.Series, config: dict) -> dict:
    psi = compute_psi(reference_scores, new_scores, config["monitoring"]["psi_bins"])
    return {"psi": psi, "alert": psi > config["monitoring"]["psi_alert_threshold"]}
