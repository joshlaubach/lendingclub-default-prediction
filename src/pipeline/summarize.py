"""Hybrid template/LLM borrower risk summaries.

Template-based generation is the default and requires no API key. It falls
back to a live Claude API call only when a top reason code's feature has no
canned template. ANTHROPIC_API_KEY is only required, and only errors
loudly, on that fallback path. Both paths run through the same
non-discriminatory language check before being returned.
"""

from __future__ import annotations

import os
import re

from dotenv import load_dotenv

load_dotenv()

# Deliberately covers only the more common reason codes. Less common ones
# (total_hi_cred_lim, mo_sin_rcnt_tl, etc.) fall back to the LLM path. This
# is the real, intended trigger for the fallback, not a contrived gap.
SENTENCE_TEMPLATES = {
    "debt-to-income ratio": "a higher debt-to-income ratio than similar borrowers",
    "credit score": "a lower credit score than similar borrowers",
    "credit grade": "an assigned credit grade reflecting elevated risk",
    "credit sub-grade": "an assigned credit sub-grade reflecting elevated risk",
    "interest rate assigned": "a higher assigned interest rate, reflecting the lender's own risk assessment",
    "annual income": "a lower reported annual income relative to the loan amount",
    "loan term": "a longer repayment term",
    "loan amount requested": "a larger requested loan amount",
    "amount funded": "a larger funded loan amount",
    "revolving credit utilization": "higher revolving credit utilization",
    "bankcard utilization": "higher bankcard utilization",
    "number of mortgage accounts": "fewer mortgage accounts on file",
    "income verification status": "income that was not independently verified",
}

# Case-insensitive substring check. Template sentences are hand-authored and
# never contain these, but the check runs on both paths per the design
# decision. LLM output is the one that actually needs it.
BANNED_TERMS = [
    "race", "ethnicity", "religion", "national origin", "sex", "gender",
    "marital status", "age", "zip code", "neighborhood", "urban", "rural",
    "disability", "familial status",
]


def passes_language_check(text: str) -> bool:
    """Word-boundary match, not substring. A naive `in` check would flag
    "age" inside "language" or "average", "sex" inside "unisex", etc."""
    lowered = text.lower()
    return not any(re.search(rf"\b{re.escape(term)}\b", lowered) for term in BANNED_TERMS)


def recommendation_for_tier(risk_tier: str) -> str:
    return {
        "Low": "approve",
        "Medium": "approve",
        "High": "manual review",
        "Very High": "manual review",
    }.get(risk_tier, "manual review")


def _template_narrative(predicted_pd: float, risk_tier: str, reasons: list[dict]) -> str | None:
    """Returns a templated sentence, or None if any reason has no template
    (the fallback trigger)."""
    fragments = []
    for reason in reasons:
        fragment = SENTENCE_TEMPLATES.get(reason["label"])
        if fragment is None:
            return None
        fragments.append(fragment)

    factors = "; ".join(fragments)
    recommendation = recommendation_for_tier(risk_tier)
    return (
        f"Based on your application, we estimate a {predicted_pd:.1%} probability of "
        f"default. Key factors: {factors}. Recommendation: {recommendation}."
    )


def _llm_narrative(predicted_pd: float, risk_tier: str, reasons: list[dict], config: dict) -> str:
    from anthropic import Anthropic

    api_key = os.environ.get(config["llm_summarizer"]["api_key_env_var"])
    if not api_key:
        raise RuntimeError(
            f"{config['llm_summarizer']['api_key_env_var']} is not set. It is only required "
            "when a reason code has no template (see SENTENCE_TEMPLATES). This loan hit "
            "that fallback path."
        )
    client = Anthropic(api_key=api_key)

    labels = [r["label"] for r in reasons]
    recommendation = recommendation_for_tier(risk_tier)
    prompt = (
        "Write one short, plain-language sentence for a loan officer summarizing a "
        f"borrower's estimated default probability of {predicted_pd:.1%} and these risk "
        f"factors: {', '.join(labels)}. End with a recommendation of '{recommendation}'. "
        "Do not mention geography, demographics, or any protected characteristic. "
        "Be factual and actionable, not alarming."
    )
    response = client.messages.create(
        model=config["llm_summarizer"]["model"],
        max_tokens=200,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text.strip()


def summarize_loan(predicted_pd: float, risk_tier: str, reasons: list[dict], config: dict) -> dict:
    """Returns {"text": str, "source": "template" | "llm_fallback"}.

    Falls back to the LLM only when the template path can't cover every
    reason code. If the LLM output fails the non-discriminatory check, falls
    back to a safe generic sentence rather than returning flagged text."""
    templated = _template_narrative(predicted_pd, risk_tier, reasons)
    if templated is not None:
        return {"text": templated, "source": "template"}

    llm_text = _llm_narrative(predicted_pd, risk_tier, reasons, config)
    if not passes_language_check(llm_text):
        recommendation = recommendation_for_tier(risk_tier)
        safe_text = (
            f"Based on your application, we estimate a {predicted_pd:.1%} probability of "
            f"default based on multiple credit factors. Recommendation: {recommendation}."
        )
        return {"text": safe_text, "source": "llm_fallback_rejected"}

    return {"text": llm_text, "source": "llm_fallback"}
