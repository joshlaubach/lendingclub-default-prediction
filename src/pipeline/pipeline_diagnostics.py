"""Diagnostics for the deployment pipeline notebook (Notebook 12).

Checks how often `summarize_loan` would actually need its LLM fallback across a real
population, using the same reason-code logic the pipeline runs, without calling the LLM.
"""

from __future__ import annotations

import numpy as np

from src.explainability.shap_reason_codes import top_reason_codes
from src.pipeline.summarize import SENTENCE_TEMPLATES


def fallback_rate(shap_values: np.ndarray, feature_names: list[str], max_reasons: int) -> dict:
    """Share of loans whose reason codes are not all covered by `SENTENCE_TEMPLATES`,
    the real trigger for `summarize_loan`'s LLM fallback path. Computed locally from
    SHAP values already on hand, with no calls to the LLM.
    """
    n = shap_values.shape[0]
    needs_fallback = 0
    for i in range(n):
        reasons = top_reason_codes(shap_values[i], feature_names, n=max_reasons)
        if any(r["label"] not in SENTENCE_TEMPLATES for r in reasons):
            needs_fallback += 1
    return {"loans": n, "needs_fallback": needs_fallback, "share": needs_fallback / n if n else 0.0}
