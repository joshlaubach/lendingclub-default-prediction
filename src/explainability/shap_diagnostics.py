"""Checks on the SHAP explanations and reason codes at scale (Notebook 10).

`shap_reason_codes.py` computes an explanation and a reason-code notice for one loan at a
time. This module checks them across every loan: how often each feature ends up in a
reason code, how the two models' feature rankings compare, and which loans to pick as
illustrative examples.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.explainability.shap_reason_codes import top_reason_codes


def reason_frequency(shap_values: np.ndarray, feature_names: list[str], max_reasons: int) -> pd.DataFrame:
    """How often each feature is one of a loan's reason codes, across every row.

    Every row is run through `top_reason_codes`, the same function the notices themselves
    use, so this exercises the real code path rather than a separate approximation.
    `share_of_loans_with_a_reason` is the denominator: the share of loans that got at
    least one reason (a loan with no positive SHAP value gets none).
    """
    n = shap_values.shape[0]
    counts = pd.Series(0, index=feature_names, dtype=int)
    with_reason = 0
    for i in range(n):
        reasons = top_reason_codes(shap_values[i], feature_names, n=max_reasons)
        if reasons:
            with_reason += 1
        for r in reasons:
            counts[r["feature"]] += 1
    table = pd.DataFrame({
        "count": counts,
        "share_of_all_loans": counts / n,
        "share_of_loans_with_a_reason": counts / with_reason if with_reason else 0.0,
    }).sort_values("count", ascending=False)
    table.attrs["loans_with_a_reason"] = with_reason
    table.attrs["loans_with_no_reason"] = n - with_reason
    return table


def mean_abs_shap(shap_values: np.ndarray, feature_names: list[str]) -> pd.Series:
    """Mean absolute SHAP value per feature, largest first: a population-level importance
    ranking, comparable to the gain-based ranking in Notebook 7."""
    values = np.abs(shap_values).mean(axis=0)
    return pd.Series(values, index=feature_names, name="mean_abs_shap").sort_values(ascending=False)


def compare_rankings(lr_ranking: pd.Series, gbm_ranking: pd.Series) -> pd.DataFrame:
    """LR's WOE-feature ranking and GBM's raw-feature ranking, joined on the shared raw
    column name (LR's `_woe` suffix stripped), each as a share of that model's total."""
    lr = lr_ranking.copy()
    lr.index = lr.index.str.replace("_woe$", "", regex=True)
    lr_share = lr / lr.sum()
    gbm_share = gbm_ranking / gbm_ranking.sum()
    shared = lr_share.index.intersection(gbm_share.index)
    table = pd.DataFrame({"lr_share": lr_share.loc[shared], "gbm_share": gbm_share.loc[shared]})
    return table.sort_values("lr_share", ascending=False)


def stratified_examples(scores: np.ndarray, n_examples: int) -> np.ndarray:
    """Row positions spread evenly across the predicted-risk distribution, by percentile.

    Picks the loan closest to each of `n_examples` evenly spaced percentiles (5th to 95th),
    so the examples cover the range instead of being an arbitrary slice. Deduplicated in
    case two percentile targets land on the same row.
    """
    targets = np.quantile(scores, np.linspace(0.05, 0.95, n_examples))
    positions = [int(np.abs(scores - t).argmin()) for t in targets]
    seen: set[int] = set()
    unique = []
    for p in positions:
        if p not in seen:
            seen.add(p)
            unique.append(p)
    return np.array(unique)
