import numpy as np
import pandas as pd

from src.features.woe_binning import (
    fit_categorical_variable,
    fit_numeric_variable,
    fit_woe,
    get_candidate_columns,
    infer_feature_dtypes,
    transform,
)


def test_missing_bin_is_informative_and_not_merged():
    rng = np.random.default_rng(2)
    n = 1000
    x = rng.uniform(0, 100, n)
    y = rng.binomial(1, 0.05 + 0.3 * (x / 100))

    missing_mask = rng.random(n) < 0.2
    x[missing_mask] = np.nan
    y[missing_mask] = rng.binomial(1, 0.6, missing_mask.sum())  # missing rows are high-risk

    info = fit_numeric_variable(pd.Series(x), pd.Series(y), n_bins=10, min_pct=0.05)

    # Higher bad rate in the missing bin -> notably negative WOE (fewer goods relative to bads).
    assert info["missing_woe"] < -0.3


def test_population_merge_respects_min_pct():
    rng = np.random.default_rng(1)
    n = 1000
    # Heavy point-mass at 0 forces qcut duplicate-edge collapsing, exercising the merge path.
    x = np.concatenate([np.zeros(900), rng.uniform(1, 100, 100)])
    rng.shuffle(x)
    y = rng.binomial(1, 0.15, n)

    info = fit_numeric_variable(pd.Series(x), pd.Series(y), n_bins=10, min_pct=0.05)
    codes = pd.cut(pd.Series(x), bins=info["edges"], labels=False, include_lowest=True)
    pop_pct = codes.value_counts(normalize=True)

    assert len(pop_pct) == 1 or (pop_pct >= 0.05 - 1e-6).all()


def test_monotonic_merge_enforced():
    rng = np.random.default_rng(0)
    n = 3000
    x = rng.uniform(0, 100, n)
    base_prob = 0.05 + 0.3 * (x / 100)
    # Inject a local dip so the raw equal-frequency bins are non-monotonic before merging.
    dip = np.where((x > 40) & (x < 50), -0.15, 0.0)
    prob = np.clip(base_prob + dip, 0.01, 0.9)
    y = rng.binomial(1, prob)

    info = fit_numeric_variable(pd.Series(x), pd.Series(y), n_bins=10, min_pct=0.02)
    woe_values = [info["bin_woe"][k] for k in sorted(info["bin_woe"])]
    diffs = np.diff(woe_values)

    assert np.all(diffs >= -1e-9) or np.all(diffs <= 1e-9)


def test_categorical_rare_categories_grouped_into_other():
    rng = np.random.default_rng(3)
    n = 1000
    cats = np.array(["A"] * 600 + ["B"] * 370 + ["C"] * 30)
    rng.shuffle(cats)
    y = rng.binomial(1, 0.15, n)

    info = fit_categorical_variable(pd.Series(cats), pd.Series(y), min_pct=0.05)

    assert info["category_to_bin"]["C"] == "__OTHER__"
    assert info["category_to_bin"]["A"] == "A"
    assert info["category_to_bin"]["B"] == "B"


def test_fit_woe_screens_out_weak_features(config):
    rng = np.random.default_rng(4)
    n = 2000
    strong = rng.uniform(0, 100, n)
    target = rng.binomial(1, 0.05 + 0.4 * (strong / 100))
    weak = rng.uniform(0, 100, n)  # unrelated to target -> ~0 IV

    train_df = pd.DataFrame(
        {"strong": strong, "weak": weak, "target": target, "issue_d": "Jan-2015", "loan_status": "x"}
    )
    woe_map, iv_summary = fit_woe(train_df, config)

    assert "strong" in woe_map["numeric"]
    assert "weak" not in woe_map["numeric"]
    strong_iv = iv_summary.set_index("column").loc["strong", "iv"]
    weak_iv = iv_summary.set_index("column").loc["weak", "iv"]
    assert strong_iv > weak_iv


def test_transform_matches_fit_and_has_no_nans(config):
    rng = np.random.default_rng(5)
    n = 500
    strong = rng.uniform(0, 100, n)
    target = rng.binomial(1, 0.05 + 0.4 * (strong / 100))
    train_df = pd.DataFrame(
        {"strong": strong, "target": target, "issue_d": "Jan-2015", "loan_status": "x"}
    )
    woe_map, _ = fit_woe(train_df, config)
    transformed = transform(train_df, woe_map)

    assert transformed.isna().sum().sum() == 0
    assert list(transformed.columns) == ["strong_woe"]


def test_get_candidate_columns_dtype_map_avoids_split_inference_bug():
    """Regression test: a column that's all-NaN in a subset (e.g. train-only
    years before a field existed) must not be misclassified as numeric just
    because that subset alone reads as float64."""
    full_df = pd.DataFrame({"sparse_col": [np.nan, np.nan, "Verified", np.nan]})
    dtype_map = infer_feature_dtypes(full_df)
    assert dtype_map["sparse_col"] == "categorical"

    all_nan_subset = full_df.iloc[[0, 1, 3]]  # entirely NaN -> reads as float64 in isolation
    numeric_cols, categorical_cols = get_candidate_columns(all_nan_subset, dtype_map)
    assert "sparse_col" in categorical_cols
    assert "sparse_col" not in numeric_cols
