import numpy as np
import pandas as pd
import pytest

from src.models.benchmarks import fit_benchmark

SETTINGS = {"n_initial_bins": 10, "min_bin_population_pct": 0.05}


def loans(n, seed):
    rng = np.random.default_rng(seed)
    grade = rng.choice(["A", "B", "C", "D"], n, p=[0.3, 0.3, 0.25, 0.15])
    fico = rng.normal(690, 30, n)
    noise = rng.normal(size=n)
    rank = pd.Series(grade).map({"A": 0, "B": 1, "C": 2, "D": 3}).to_numpy()
    logit = -2.2 + 0.5 * rank - 0.02 * (fico - 690)
    return pd.DataFrame({
        "grade": grade, "fico": fico, "noise": noise,
        "target": rng.binomial(1, 1 / (1 + np.exp(-logit))),
    })


def test_grade_only_benchmark_beats_chance_and_keeps_the_column():
    out = fit_benchmark(loans(6000, 0), loans(3000, 1), ["grade"], SETTINGS)
    assert out["feature_columns"] == ["grade_woe"]
    assert "grade" in out["woe_map"]["categorical"]
    assert out["val_auc"] > 0.6


def test_fico_only_benchmark_uses_a_numeric_woe_map():
    out = fit_benchmark(loans(6000, 0), loans(3000, 1), ["fico"], SETTINGS)
    assert "fico" in out["woe_map"]["numeric"]
    assert out["val_auc"] > 0.6


def test_val_predictions_are_probabilities_aligned_with_validation_rows():
    val = loans(3000, 1)
    out = fit_benchmark(loans(6000, 0), val, ["grade", "fico"], SETTINGS)
    assert len(out["val_pred"]) == len(val)
    assert ((out["val_pred"] > 0) & (out["val_pred"] < 1)).all()


def test_an_uninformative_column_is_still_kept_because_the_iv_screen_is_off():
    out = fit_benchmark(loans(6000, 0), loans(3000, 1), ["noise"], SETTINGS)
    assert "noise" in out["woe_map"]["numeric"]
    assert out["val_auc"] == pytest.approx(0.5, abs=0.05)


def test_woe_is_fitted_on_train_only():
    train, val = loans(6000, 0), loans(3000, 1)
    val_shifted = val.assign(fico=val["fico"] + 500)
    a = fit_benchmark(train, val, ["fico"], SETTINGS)
    b = fit_benchmark(train, val_shifted, ["fico"], SETTINGS)
    np.testing.assert_array_equal(a["woe_map"]["numeric"]["fico"]["edges"], b["woe_map"]["numeric"]["fico"]["edges"])


def test_missing_column_raises_key_error():
    with pytest.raises(KeyError):
        fit_benchmark(loans(500, 0), loans(500, 1), ["nope"], SETTINGS)
