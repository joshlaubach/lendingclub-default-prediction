import numpy as np
import pytest

from src.pipeline import summarize
from src.pipeline.summarize import passes_language_check, summarize_loan


def test_passes_language_check_flags_banned_terms():
    assert passes_language_check("a higher debt-to-income ratio and lower income")
    assert not passes_language_check("borrower lives in an urban area")
    assert not passes_language_check("applicant's age was a factor")


def test_summarize_loan_uses_template_when_all_reasons_covered(config):
    reasons = [
        {"feature": "dti_woe", "label": "debt-to-income ratio", "shap_value": 0.5},
        {"feature": "fico_range_low_woe", "label": "credit score", "shap_value": 0.3},
    ]
    result = summarize_loan(0.25, "High", reasons, config)
    assert result["source"] == "template"
    assert "debt-to-income ratio" in result["text"]
    assert passes_language_check(result["text"])


def test_summarize_loan_raises_without_api_key_on_fallback(monkeypatch, config):
    monkeypatch.delenv(config["llm_summarizer"]["api_key_env_var"], raising=False)
    reasons = [{"feature": "tot_hi_cred_lim_woe", "label": "total high credit limit", "shap_value": 0.4}]
    with pytest.raises(RuntimeError):
        summarize_loan(0.25, "High", reasons, config)


def test_summarize_loan_calls_llm_fallback_when_untemplated(monkeypatch, config):
    reasons = [{"feature": "tot_hi_cred_lim_woe", "label": "total high credit limit", "shap_value": 0.4}]

    monkeypatch.setattr(
        summarize, "_llm_narrative", lambda pd_, tier, reasons, cfg: "a plain-language risk summary"
    )
    result = summarize_loan(0.25, "High", reasons, config)
    assert result["source"] == "llm_fallback"
    assert result["text"] == "a plain-language risk summary"


def test_summarize_loan_rejects_discriminatory_llm_output(monkeypatch, config):
    reasons = [{"feature": "tot_hi_cred_lim_woe", "label": "total high credit limit", "shap_value": 0.4}]

    monkeypatch.setattr(
        summarize, "_llm_narrative", lambda pd_, tier, reasons, cfg: "denied due to urban zip code"
    )
    result = summarize_loan(0.25, "High", reasons, config)
    assert result["source"] == "llm_fallback_rejected"
    assert passes_language_check(result["text"])


def test_fallback_rate_counts_loans_with_any_untemplated_reason():
    from src.pipeline.pipeline_diagnostics import fallback_rate

    # Two loans: one whose only reason ("debt-to-income ratio") is templated, one whose
    # only reason ("total high credit limit") is not.
    shap_values = np.array([[0.5, -0.1], [-0.1, 0.5]])
    result = fallback_rate(shap_values, ["dti_woe", "tot_hi_cred_lim_woe"], max_reasons=5)
    assert result["loans"] == 2
    assert result["needs_fallback"] == 1
    assert result["share"] == 0.5
