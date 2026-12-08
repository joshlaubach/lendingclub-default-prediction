import numpy as np
import pandas as pd

from src.explainability.shap_diagnostics import (
    compare_rankings,
    mean_abs_shap,
    reason_frequency,
    stratified_examples,
)
from src.explainability.shap_reason_codes import label_for, reason_code_sentence, top_reason_codes


def test_label_for_strips_the_woe_suffix_and_falls_back_to_the_raw_name():
    assert label_for("dti_woe") == "debt-to-income ratio"
    assert label_for("some_new_feature_woe") == "some new feature"


def test_label_for_deduplicates_the_two_fico_columns():
    assert label_for("fico_range_low_woe") == label_for("fico_range_high_woe")


def test_top_reason_codes_keeps_only_positive_contributions_sorted_largest_first():
    reasons = top_reason_codes(np.array([-0.3, 0.5, 0.1, 0.0]), ["a", "b", "c", "d"], n=5)
    assert [r["feature"] for r in reasons] == ["b", "c"]


def test_top_reason_codes_respects_the_cap():
    reasons = top_reason_codes(np.array([0.5, 0.4, 0.3, 0.2, 0.1, 0.05]), list("abcdef"), n=3)
    assert len(reasons) == 3


def test_top_reason_codes_deduplicates_by_label_not_by_column():
    reasons = top_reason_codes(np.array([0.5, 0.3]), ["fico_range_low_woe", "fico_range_high_woe"], n=5)
    assert len(reasons) == 1
    assert reasons[0]["feature"] == "fico_range_low_woe"


def test_top_reason_codes_returns_empty_when_nothing_pushed_risk_up():
    assert top_reason_codes(np.array([-0.2, -0.1, 0.0]), ["a", "b", "c"], n=5) == []


def test_reason_code_sentence_uses_the_fallback_when_there_are_no_reasons():
    s = reason_code_sentence(1, 0.1, [])
    assert "No single factor stood out" in s


def test_reason_code_sentence_lists_reasons_in_order():
    reasons = [{"feature": "a", "label": "alpha", "shap_value": 0.2}, {"feature": "b", "label": "beta", "shap_value": 0.1}]
    s = reason_code_sentence(1, 0.25, reasons)
    assert "(1) alpha; (2) beta" in s


def test_reason_frequency_counts_match_a_hand_worked_example():
    shap_values = np.array([
        [0.5, -0.1, 0.2],   # a, c are reasons (a first)
        [-0.5, 0.3, 0.0],   # b is the only reason
        [-0.1, -0.1, -0.1],  # no reason
    ])
    table = reason_frequency(shap_values, ["a", "b", "c"], max_reasons=5)
    assert table.loc["a", "count"] == 1
    assert table.loc["b", "count"] == 1
    assert table.loc["c", "count"] == 1
    assert table.attrs["loans_with_a_reason"] == 2
    assert table.attrs["loans_with_no_reason"] == 1
    assert table.loc["a", "share_of_loans_with_a_reason"] == 0.5


def test_mean_abs_shap_ranks_the_largest_magnitude_feature_first():
    shap_values = np.array([[0.1, -0.5], [0.2, 0.4]])
    ranking = mean_abs_shap(shap_values, ["small", "big"])
    assert list(ranking.index) == ["big", "small"]


def test_compare_rankings_joins_on_the_stripped_woe_suffix():
    lr = pd.Series({"dti_woe": 0.3, "grade_woe": 0.1})
    gbm = pd.Series({"dti": 0.6, "grade": 0.2, "sub_grade": 0.5})
    comparison = compare_rankings(lr, gbm)
    assert set(comparison.index) == {"dti", "grade"}
    assert comparison.loc["dti", "lr_share"] > comparison.loc["grade", "lr_share"]


def test_stratified_examples_spans_the_low_and_high_ends():
    rng = np.random.default_rng(0)
    scores = rng.uniform(0, 1, 5000)
    idx = stratified_examples(scores, n_examples=12)
    assert scores[idx].min() < 0.15
    assert scores[idx].max() > 0.85


def test_stratified_examples_has_no_duplicate_rows():
    rng = np.random.default_rng(0)
    scores = rng.uniform(0, 1, 5000)
    idx = stratified_examples(scores, n_examples=12)
    assert len(idx) == len(set(idx))


def test_every_model_feature_has_a_proper_label():
    """Guards against a feature the WOE screen keeps but FEATURE_LABELS never learned
    about, which would silently show up as a raw column name in a real reason code
    (caught once for mo_sin_old_rev_tl_op, inq_last_6mths, and home_ownership).

    Fits a small logistic model on synthetic WOE features named like the real ones,
    so the test needs no saved model file."""
    from src.explainability.shap_reason_codes import FEATURE_LABELS, _clean_feature_name
    from src.models.train_logistic import train_logistic

    rng = np.random.default_rng(0)
    names = ["dti_woe", "inq_last_6mths_woe", "home_ownership_woe", "mo_sin_old_rev_tl_op_woe"]
    X = pd.DataFrame(rng.normal(size=(400, len(names))), columns=names)
    y = (X["dti_woe"] + rng.normal(size=400) > 0).astype(int)
    frame = X.assign(target=y)

    lr_result = train_logistic(frame.iloc[:300], frame.iloc[300:])

    raw = {_clean_feature_name(c) for c in lr_result["feature_columns"]}
    missing = raw - set(FEATURE_LABELS)
    assert raw == {n.removesuffix("_woe") for n in names}
    assert not missing, f"no label for: {sorted(missing)}"


def test_every_compact_feature_has_a_proper_label():
    from src.data.load_data import load_config
    from src.explainability.shap_reason_codes import FEATURE_LABELS

    sets = load_config()["application_model"]["feature_sets"]
    compact = set(sets["compact"]) | set(sets["compact_no_home"])
    assert compact - set(FEATURE_LABELS) == set()
