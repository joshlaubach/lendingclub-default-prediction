"""Template borrower risk summaries.

A summary states the model's predicted default probability, the illustrative risk tier,
and the inputs that raised this applicant's estimate most compared with the average
applicant (its reason codes), in order. It says nothing the model output does not contain:
no direction words such as "higher" or "lower", because a WOE-binned input can raise risk
at either end of its range, and no approve or decline recommendation, because the tiers
are a hypothetical policy.

These sentences illustrate reason codes. They are not adverse action notices, which need
legally reviewed reason statements.
"""

from __future__ import annotations


def summarize_loan(predicted_pd: float, risk_tier: str, reasons: list[dict]) -> str:
    """One deterministic sentence from a PD, a tier and `top_reason_codes`-style reasons."""
    head = f"Estimated probability of default: {predicted_pd:.1%} (illustrative risk tier: {risk_tier})."
    if not reasons:
        return f"{head} No input raised the estimate above that of the average applicant."
    listed = "; ".join(f"({i + 1}) {r['label']}" for i, r in enumerate(reasons))
    return f"{head} Inputs that raised the estimate most, compared with the average applicant: {listed}."
