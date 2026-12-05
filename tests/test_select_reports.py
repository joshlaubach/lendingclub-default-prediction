import numpy as np
import pandas as pd
import pytest

from src.models.metrics import score_metrics
from src.pipeline.select_reports import (
    calibration_choice,
    choose_calibration,
    fairness_tables,
    incremental_value,
    psi_table,
    subgroup_auc,
    validation_halves,
)

ORDER = ["none", "intercept_shift", "platt"]


def test_choose_calibration_keeps_none_when_gains_are_within_tolerance():
    method, reason = choose_calibration({"none": 0.5000, "intercept_shift": 0.49995, "platt": 0.49992}, ORDER, 1e-4)
    assert method == "none"
    assert "no later method" in reason


def test_choose_calibration_ties_keep_the_earlier_method():
    method, _ = choose_calibration({"none": 0.4, "intercept_shift": 0.4, "platt": 0.4}, ORDER, 1e-4)
    assert method == "none"


def test_choose_calibration_gain_exactly_at_tolerance_does_not_replace():
    method, _ = choose_calibration({"none": 0.5, "intercept_shift": 0.4999, "platt": 0.5}, ORDER, 0.0001 + 1e-12)
    assert method == "none"


def test_choose_calibration_later_method_must_beat_the_current_choice_not_the_first():
    losses = {"none": 0.50, "intercept_shift": 0.40, "platt": 0.39995}
    method, reason = choose_calibration(losses, ORDER, 1e-4)
    assert method == "intercept_shift"
    assert "intercept_shift lowers log loss" in reason


def test_choose_calibration_platt_wins_when_clearly_better():
    method, _ = choose_calibration({"none": 0.5, "intercept_shift": 0.45, "platt": 0.40}, ORDER, 1e-4)
    assert method == "platt"


def test_choose_calibration_rejects_empty_order_and_missing_losses():
    with pytest.raises(ValueError):
        choose_calibration({}, [], 1e-4)
    with pytest.raises(KeyError):
        choose_calibration({"none": 0.5}, ORDER, 1e-4)


def _val(n=1200, seed=3):
    rng = np.random.default_rng(seed)
    months = pd.date_range("2015-01-01", "2015-12-01", freq="MS")
    val = pd.DataFrame({
        "issue_d_parsed": rng.choice(months, n),
        "sub_grade": rng.choice(["A1", "B2", "C3", "D4"], n),
        "home_ownership": rng.choice(["RENT", "OWN", "MORTGAGE", "ANY"], n),
        "addr_state": rng.choice(["CA", "NY", "TX", "ZZ"], n),
    })
    logit = rng.normal(-1.5, 1.0, n)
    val["target"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return val, logit


def _config():
    return {
        "model_selection": {
            "validation_fit_months": ["2015-01", "2015-06"], "validation_eval_months": ["2015-07", "2015-12"],
            "calibration_methods": ORDER, "calibration_tolerance": 1e-4, "n_bootstrap": 10, "seed": 1,
            "confidence": 0.9, "incremental_base_column": "sub_grade", "fairness_approval_rates": [0.7, 0.9],
        },
        "evaluation": {"calibration_bins": 5},
        "monitoring": {"psi_bins": 5, "psi_alert_threshold": 0.25},
        "fairness": {"min_reference_group_n": 20},
    }


def test_validation_halves_split_by_inclusive_months():
    val, _ = _val()
    fit, held = validation_halves(val, _config())
    assert not (fit & held).any() and (fit | held).all()
    assert val.loc[fit, "issue_d_parsed"].max() < pd.Timestamp("2015-07-01")
    assert val.loc[held, "issue_d_parsed"].min() >= pd.Timestamp("2015-07-01")


def test_validation_halves_reject_overlap_and_single_class():
    val, _ = _val()
    cfg = _config()
    cfg["model_selection"]["validation_eval_months"] = ["2015-06", "2015-12"]
    with pytest.raises(ValueError, match="overlap"):
        validation_halves(val, cfg)
    one_class = val.assign(target=0)
    with pytest.raises(ValueError, match="both classes"):
        validation_halves(one_class, _config())


def test_calibration_choice_returns_one_row_per_method_with_one_chosen():
    val, logit = _val()
    fit, held = validation_halves(val, _config())
    y = val["target"].to_numpy()
    out = calibration_choice("demo", y[fit], logit[fit], y[held], logit[held], _config())
    assert list(out["rows"]["method"]) == ORDER
    assert out["rows"]["chosen"].sum() == 1
    assert out["rows"].loc[out["rows"]["chosen"], "method"].item() == out["method"]
    assert set(out["deciles"]["method"]) == {out["method"]}
    assert "log_loss" in out["rows"].columns


def test_calibration_choice_rejects_an_unknown_method():
    val, logit = _val()
    cfg = _config()
    cfg["model_selection"]["calibration_methods"] = ["none", "isotonic"]
    fit, held = validation_halves(val, _config())
    y = val["target"].to_numpy()
    with pytest.raises(ValueError, match="isotonic"):
        calibration_choice("demo", y[fit], logit[fit], y[held], logit[held], cfg)


def test_incremental_value_reports_gain_for_an_informative_logit_and_none_for_noise():
    val, logit = _val(n=3000)
    fit, held = validation_halves(val, _config())
    good = incremental_value("signal", val, logit, fit, held, _config())
    noise = incremental_value("noise", val, np.random.default_rng(0).normal(size=len(val)), fit, held, _config())
    assert good["lr_p_value"] < 1e-6 and noise["lr_p_value"] > 0.001
    assert good["eval_auc_gain"] > noise["eval_auc_gain"]
    assert good["n_fit"] + good["n_eval"] == len(val)
    assert good["gain_ci_low"] <= good["eval_auc_gain"] + 0.05


def test_incremental_value_handles_a_level_unseen_in_the_fit_half():
    val, logit = _val(n=3000)
    fit, held = validation_halves(val, _config())
    val = val.copy()
    val.loc[held & (val.index % 50 == 0), "sub_grade"] = "Z9"
    out = incremental_value("x", val, logit, fit, held, _config())
    assert np.isfinite(out["eval_auc_combined"])


def test_incremental_value_keeps_the_fit_reference_when_the_eval_half_lacks_it():
    # Fit half: A1 (riskiest), B1 (safest), C1. Eval half: B1 and C1 only. Dummies built
    # separately on the eval half would drop B1 as its reference, then score B1 loans as A1.
    rng = np.random.default_rng(3)
    rates = {"A1": 0.40, "B1": 0.05, "C1": 0.20}
    fit_grades = np.repeat(["A1", "B1", "C1"], 600)
    eval_grades = np.repeat(["B1", "C1"], 900)
    grades = np.concatenate([fit_grades, eval_grades])
    target = (rng.random(len(grades)) < np.array([rates[g] for g in grades])).astype(int)
    val = pd.DataFrame({"sub_grade": grades, "target": target})
    fit = np.arange(len(val)) < len(fit_grades)
    out = incremental_value("x", val, rng.normal(size=len(val)), fit, ~fit, _config())
    assert out["eval_auc_base"] > 0.6


def test_level_indicators_use_the_given_levels_not_the_data():
    from src.models.incremental import level_indicators

    x = level_indicators(pd.Series(["B1", "C1", "B1", None, "Z9"]), "sub_grade", ["A1", "B1", "C1"])
    assert list(x.columns) == ["sub_grade_B1", "sub_grade_C1"]
    assert x["sub_grade_B1"].tolist() == [1.0, 0.0, 1.0, 0.0, 0.0]
    assert x["sub_grade_C1"].tolist() == [0.0, 1.0, 0.0, 0.0, 0.0]


def test_subgroup_auc_is_nan_for_single_class_groups():
    y = np.array([0, 1, 0, 1, 0, 0])
    pred = np.array([0.1, 0.9, 0.2, 0.8, 0.3, 0.4])
    groups = {"g": pd.Series(["a", "a", "a", "a", "b", "b"])}
    out = subgroup_auc("m", y, pred, groups).set_index("group")
    assert out.loc["a", "auc"] == 1.0
    assert np.isnan(out.loc["b", "auc"])


def test_fairness_tables_cover_both_group_types_and_every_rate():
    val, logit = _val()
    pred = 1 / (1 + np.exp(-logit))
    fair, aucs = fairness_tables("demo", val, pred, _config())
    assert set(fair["group_type"]) == {"home_ownership_group", "region"}
    assert set(fair["approval_rate_target"]) == {0.7, 0.9}
    assert {"adverse_impact_ratio_ci_low", "adverse_impact_ratio_ci_high", "n"} <= set(fair.columns)
    assert set(aucs["group_type"]) == {"home_ownership_group", "region"}
    assert "Unknown" in set(aucs["group"])


def test_psi_table_reports_missing_shares_and_is_near_zero_for_identical_frames():
    rng = np.random.default_rng(0)
    x = rng.normal(size=2000)
    train = pd.DataFrame({"a": x, "b": np.where(rng.random(2000) < 0.3, np.nan, x)})
    val = pd.DataFrame({"a": x.copy(), "b": np.where(rng.random(2000) < 0.1, np.nan, x)})
    pairs = {"m": (1 / (1 + np.exp(-x)), 1 / (1 + np.exp(-x)))}
    table = psi_table(pairs, train, val, ["a", "b"], _config()).set_index("name")
    assert table.loc["m", "kind"] == "score" and table.loc["m", "psi"] < 1e-3
    assert table.loc["b", "missing_share_reference"] == pytest.approx(0.3, abs=0.05)
    assert table.loc["b", "missing_share_new"] == pytest.approx(0.1, abs=0.05)
    assert table.loc["a", "n_reference"] == 2000


def test_psi_table_gives_nan_when_an_input_is_entirely_missing():
    train = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    val = pd.DataFrame({"a": [np.nan] * 3})
    row = psi_table({}, train, val, ["a"], _config()).iloc[0]
    assert np.isnan(row["psi"]) and row["missing_share_new"] == 1.0 and not row["alert"]


def test_psi_alert_fires_for_a_shifted_input():
    rng = np.random.default_rng(1)
    train = pd.DataFrame({"a": rng.normal(size=2000)})
    val = pd.DataFrame({"a": rng.normal(3, 1, 2000)})
    assert bool(psi_table({}, train, val, ["a"], _config()).iloc[0]["alert"])


def test_score_metrics_is_used_for_the_calibration_rows():
    val, logit = _val()
    fit, held = validation_halves(val, _config())
    y = val["target"].to_numpy()
    rows = calibration_choice("d", y[fit], logit[fit], y[held], logit[held], _config())["rows"]
    none = rows[rows["method"] == "none"].iloc[0]
    direct = score_metrics(y[held], 1 / (1 + np.exp(-logit[held])))
    assert none["log_loss"] == pytest.approx(direct["log_loss"])
