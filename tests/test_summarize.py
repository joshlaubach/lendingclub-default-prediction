from src.pipeline.summarize import summarize_loan


def test_summary_lists_every_reason_in_order():
    reasons = [
        {"feature": "dti_woe", "label": "debt-to-income ratio", "shap_value": 0.5},
        {"feature": "tot_hi_cred_lim_woe", "label": "total high credit limit", "shap_value": 0.3},
    ]
    text = summarize_loan(0.2512, "Very High", reasons)
    assert text == (
        "Estimated probability of default: 25.1% (illustrative risk tier: Very High). Inputs that raised "
        "the estimate most, compared with the average applicant: (1) debt-to-income ratio; "
        "(2) total high credit limit."
    )


def test_summary_without_reasons_says_none_raised_the_estimate():
    text = summarize_loan(0.04, "Low", [])
    assert "No input raised the estimate" in text
    assert "4.0%" in text


def test_summary_is_deterministic_and_makes_no_recommendation():
    reasons = [{"feature": "purpose_woe", "label": "stated loan purpose", "shap_value": 0.1}]
    first = summarize_loan(0.1, "Medium", reasons)
    assert first == summarize_loan(0.1, "Medium", reasons)
    assert "approve" not in first.lower() and "review" not in first.lower()
