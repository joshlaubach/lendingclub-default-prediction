import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from src.models.incremental import nested_lr_test, out_of_sample_combination, paired_auc_difference


def make_frame(n, seed, new_weight):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n), "new": rng.normal(size=n)})
    df["target"] = rng.binomial(1, expit(-1.0 + 0.8 * df["x1"] + 0.5 * df["x2"] + new_weight * df["new"]))
    return df


def test_nested_test_rejects_when_the_new_score_carries_signal():
    df = make_frame(5000, 0, new_weight=0.6)
    out = nested_lr_test(df["target"], df[["x1", "x2"]], df["new"].to_numpy())
    assert out["df"] == 1
    assert out["p_value"] < 1e-6
    assert out["llf_full"] > out["llf_base"]
    assert out["lr_statistic"] == pytest.approx(2 * (out["llf_full"] - out["llf_base"]))


def test_nested_test_does_not_reject_for_a_pure_noise_score():
    df = make_frame(5000, 1, new_weight=0.0)
    out = nested_lr_test(df["target"], df[["x1", "x2"]], df["new"].to_numpy())
    assert out["p_value"] > 0.01


def test_nested_test_counts_degrees_of_freedom_for_a_two_column_score():
    df = make_frame(2000, 2, new_weight=0.3)
    new = np.column_stack([df["new"], df["new"] ** 2])
    assert nested_lr_test(df["target"], df[["x1", "x2"]], new)["df"] == 2


def test_nested_test_rejects_mismatched_lengths():
    df = make_frame(100, 3, new_weight=0.0)
    with pytest.raises(ValueError):
        nested_lr_test(df["target"], df[["x1"]], np.zeros(50))


def test_paired_auc_difference_excludes_zero_for_a_better_score():
    df = make_frame(4000, 4, new_weight=0.0)
    good = df["x1"] * 0.8 + df["x2"] * 0.5
    bad = df["x1"] * 0.8
    out = paired_auc_difference(df["target"], good, bad, n_bootstrap=200, seed=0)
    assert out["difference"] > 0
    assert 0 < out["ci_low"] < out["difference"] < out["ci_high"]


def test_paired_auc_difference_is_zero_for_identical_scores():
    df = make_frame(1000, 5, new_weight=0.0)
    out = paired_auc_difference(df["target"], df["x1"], df["x1"], n_bootstrap=50, seed=0)
    assert out["difference"] == 0 and out["ci_low"] == 0 and out["ci_high"] == 0


def test_paired_auc_difference_is_reproducible_for_a_seed():
    df = make_frame(1000, 6, new_weight=0.0)
    a = paired_auc_difference(df["target"], df["x1"], df["x2"], n_bootstrap=50, seed=7)
    b = paired_auc_difference(df["target"], df["x1"], df["x2"], n_bootstrap=50, seed=7)
    assert a == b


def test_out_of_sample_combination_shows_a_gain_when_the_score_is_informative():
    fit, ev = make_frame(5000, 7, 0.9), make_frame(5000, 8, 0.9)
    out = out_of_sample_combination(fit, ev, ["x1", "x2"], "new")
    assert out["auc_gain"] > 0.02
    assert len(out["combined_pred"]) == len(ev)
    assert "new" in out["combined_params"]


def test_out_of_sample_combination_gain_is_near_zero_for_a_noise_score():
    fit, ev = make_frame(5000, 9, 0.0), make_frame(5000, 10, 0.0)
    out = out_of_sample_combination(fit, ev, ["x1", "x2"], "new")
    assert abs(out["auc_gain"]) < 0.01


def test_out_of_sample_combination_does_not_use_the_eval_labels():
    fit, ev = make_frame(3000, 11, 0.5), make_frame(3000, 12, 0.5)
    flipped = ev.assign(target=1 - ev["target"])
    a = out_of_sample_combination(fit, ev, ["x1", "x2"], "new")
    b = out_of_sample_combination(fit, flipped, ["x1", "x2"], "new")
    np.testing.assert_array_equal(a["combined_pred"], b["combined_pred"])


def test_paired_auc_difference_rejects_a_single_class_target():
    y = np.zeros(50)
    scores = np.linspace(0, 1, 50)

    with pytest.raises(ValueError, match="both classes"):
        paired_auc_difference(y, scores, scores[::-1], n_bootstrap=5)
