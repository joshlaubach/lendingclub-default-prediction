import numpy as np
import pandas as pd

from src.features.woe_binning import fit_numeric_variable
from src.features.woe_diagnostics import (
    auc_gain_intervals,
    bin_table,
    bootstrap_iv,
    covariates_by_bin,
    fit_edges,
    residualize,
    summarize_iv,
)


def u_shaped(n=20000, seed=0):
    rng = np.random.default_rng(seed)
    x = pd.Series(rng.uniform(0, 100, n))
    p = 0.05 + 0.0004 * (x - 30) ** 2 / 10
    y = pd.Series(rng.binomial(1, p.clip(0, 1)))
    return x, y


def test_monotone_switch_changes_bins_on_u_shaped_data():
    x, y = u_shaped()
    with_merge = fit_edges(x, y, 10, 0.02, enforce_monotone=True)
    without = fit_edges(x, y, 10, 0.02, enforce_monotone=False)
    assert len(without) > len(with_merge)


def test_monotone_switch_defaults_to_the_pipeline_behaviour():
    x, y = u_shaped()
    default = fit_numeric_variable(x, y, 10, 0.02)["edges"]
    assert np.array_equal(default, fit_edges(x, y, 10, 0.02, enforce_monotone=True))


def test_bin_table_information_value_matches_the_fit():
    x, y = u_shaped()
    info = fit_numeric_variable(x, y, 10, 0.05, enforce_monotone=False)
    table = bin_table(x, y, info["edges"])
    assert np.isclose(table["iv_part"].sum(), info["iv"])
    assert table["loans"].sum() == len(x)


def test_bin_table_ignores_missing_values():
    x, y = u_shaped(2000)
    edges = fit_edges(x, y, 5, 0.05)
    x_missing = x.copy()
    x_missing.iloc[:100] = np.nan
    assert bin_table(x_missing, y, edges)["loans"].sum() == len(x) - 100


def test_residualize_removes_the_linear_part():
    rng = np.random.default_rng(1)
    z = pd.DataFrame({"a": rng.normal(size=5000), "b": rng.normal(size=5000)})
    y = pd.Series(2 * z["a"] - z["b"] + rng.normal(size=5000))
    resid, r2 = residualize(y, z)
    assert abs(np.corrcoef(resid, z["a"])[0, 1]) < 1e-8
    assert 0.7 < r2 < 0.9


def test_bootstrap_iv_is_reproducible_and_brackets_the_estimate(config):
    x, y = u_shaped(4000)
    df = pd.DataFrame({"x": x, "target": y})
    a = bootstrap_iv(df, {"x": "numeric"}, config, 10, seed=3)
    b = bootstrap_iv(df, {"x": "numeric"}, config, 10, seed=3)
    assert a.equals(b)
    point = pd.Series({"x": fit_numeric_variable(x, y, 10, 0.05)["iv"]})
    summary = summarize_iv(point, bootstrap_iv(df, {"x": "numeric"}, config, 30, seed=3), 0.95)
    assert summary.loc["x", "ci_low"] <= summary.loc["x", "iv"] * 1.5
    assert summary.loc["x", "ci_low"] < summary.loc["x", "ci_high"]


def test_covariates_by_bin_averages_within_bins():
    frame = pd.DataFrame({"dti": np.arange(100.0), "fico": np.arange(100.0) * 2})
    edges = np.array([-np.inf, 49.5, np.inf])
    out = covariates_by_bin(frame, "dti", edges, {"fico": "mean"})
    assert out["loans"].tolist() == [50, 50]
    assert np.isclose(out.loc[0, "fico"], 49.0)


def test_auc_gain_is_zero_for_the_baseline():
    rng = np.random.default_rng(2)
    y = rng.binomial(1, 0.3, 3000)
    good = y + rng.normal(size=3000)
    weak = rng.normal(size=3000)
    gains = auc_gain_intervals(y, {"base": weak, "better": good}, "base", 20, 0.95, seed=1)
    assert gains.loc["base", "auc_gain"] == 0
    assert gains.loc["better", "ci_low"] > 0
