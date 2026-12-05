import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.data.load_data import load_config
from src.features.application_features import assert_no_excluded
from src.features.woe_binning import fit_woe, save_woe_map, transform
from src.models import train_gbm as gbm_module
from src.models.train_logistic import save_model
from src.pipeline import select
from src.pipeline.prepare import prepare_populations
from tests.select_synthetic import make_config_file, synthetic_raw

EXPECTED_FILES = {
    "population_counts.csv", "window_comparison.csv", "candidates_validation.csv", "lr_grids.csv",
    "coefficients.csv", "iv_full.csv", "auc_differences.csv", "calibration_choice.csv",
    "calibration_deciles.csv", "incremental_value.csv", "fairness.csv", "subgroup_auc.csv",
    "psi_validation.csv", "selection_run.json",
}


@pytest.fixture(scope="module")
def raw():
    return synthetic_raw()


@pytest.fixture
def setup(tmp_path, raw, monkeypatch):
    """A temp config, a stand-in raw file, and a loader spy that returns the synthetic frame."""
    raw_file = tmp_path / "accepted.csv"
    raw_file.write_text("synthetic\n", encoding="utf-8")
    calls = []

    def loader(config, downcast=False):
        calls.append(downcast)
        return raw.copy()

    monkeypatch.setattr(select, "load_accepted_loans", loader)
    return {"config": make_config_file(tmp_path, raw_file), "out": tmp_path / "out", "cache": tmp_path / "cache", "calls": calls, "raw_file": raw_file}


@pytest.fixture(scope="module")
def completed(tmp_path_factory, raw):
    """One full run with the GBM path on a 1-setting grid, shared by the output checks."""
    tmp = tmp_path_factory.mktemp("run")
    raw_file = tmp / "accepted.csv"
    raw_file.write_text("synthetic\n", encoding="utf-8")
    config_path = make_config_file(tmp, raw_file)
    mp = pytest.MonkeyPatch()
    mp.setattr(select, "load_accepted_loans", lambda config, downcast=False: raw.copy())
    record = select.run_selection(config_path, tmp / "out", tmp / "cache", True, skip_gbm=False)
    yield {"record": record, "out": tmp / "out", "config": load_config(config_path)}
    mp.undo()


def _diff(low, high, difference=0.0):
    return {"ci_low": low, "ci_high": high, "difference": difference, "confidence": 0.95}


def test_choose_window_takes_the_later_window_when_interval_excludes_zero_upward():
    window, reason = select.choose_window(_diff(0.001, 0.01, 0.005), "2007-06", "2012-07")
    assert window == "2012-07" and "excludes zero" in reason


def test_choose_window_takes_the_earlier_window_when_interval_excludes_zero_downward():
    window, reason = select.choose_window(_diff(-0.01, -0.001, -0.005), "2007-06", "2012-07")
    assert window == "2007-06" and "earlier" in reason


def test_choose_window_defaults_to_later_when_interval_includes_zero():
    window, reason = select.choose_window(_diff(-0.004, 0.006, -0.001), "2007-06", "2012-07")
    assert window == "2012-07" and "includes zero" in reason


def test_choose_window_treats_an_interval_touching_zero_as_including_it():
    assert select.choose_window(_diff(0.0, 0.01, 0.005), "a", "b")[0] == "b"
    assert select.choose_window(_diff(-0.01, 0.0, -0.005), "a", "b")[0] == "b"


def test_json_safe_turns_nan_and_numpy_into_native_values():
    out = select.json_safe({"a": np.nan, "b": np.float32(1.5), "c": [np.int64(2), np.bool_(True), float("inf")], 3: "x"})
    assert out == {"a": None, "b": 1.5, "c": [2, True, None], "3": "x"}
    json.dumps(out, allow_nan=False)


def test_gbm_settings_list_is_the_product_of_the_grid():
    config = load_config()
    settings = select.gbm_settings_list(config)
    assert len(settings) == 8
    assert {"learning_rate": 0.05, "max_depth": 3, "min_child_samples": 200} in settings


def test_run_writes_every_output_and_a_parseable_record(completed):
    names = {p.name for p in completed["out"].iterdir()}
    assert EXPECTED_FILES <= names and "gbm_grid.csv" in names
    record = json.loads((completed["out"] / "selection_run.json").read_text(encoding="utf-8"))
    assert set(record["output_files"]) == names
    assert record["chosen_window"] in completed["config"]["application_model"]["training_window_starts"]
    assert set(record["calibration"]) == set(select.DEPLOYABLE)
    assert record["gbm_settings"]["max_depth"] == 2
    assert record["git_sha"] is None or len(record["git_sha"]) == 40
    assert "optimistic" in " ".join(record["notes"])


def test_candidate_table_has_every_model_kind_and_metric(completed):
    table = pd.read_csv(completed["out"] / "candidates_validation.csv").set_index("name")
    assert {"compact", "compact_no_home", "full", "pricing_aware", "grade_only", "sub_grade_int_rate", "fico_only", "lightgbm_full"} <= set(table.index)
    assert table.loc["compact", "kind"] == "deployable" and table.loc["pricing_aware", "kind"] == "benchmark"
    assert table.loc["full", "roc_auc"] > 0.5 and "calibration_slope" in table.columns
    assert "optimistic" in table.loc["lightgbm_full", "note"]


def test_deployable_candidates_never_use_excluded_columns(completed):
    coefs = pd.read_csv(completed["out"] / "coefficients.csv")
    config = completed["config"]
    for name in select.DEPLOYABLE:
        raw_cols = coefs.loc[coefs["candidate"] == name, "model_column"].str.removesuffix("_woe").tolist()
        assert raw_cols
        assert_no_excluded(raw_cols, config)
    pricing = coefs.loc[coefs["candidate"] == "pricing_aware", "model_column"]
    assert pricing.str.startswith("sub_grade").any()
    assert not coefs.loc[coefs["candidate"] == "full", "model_column"].str.startswith(("grade", "sub_grade", "int_rate")).any()


def test_coefficient_sign_flag_matches_the_sign(completed):
    coefs = pd.read_csv(completed["out"] / "coefficients.csv")
    assert (coefs["positive_coefficient"] == (coefs["coefficient"] > 0)).all()


def test_window_comparison_flags_exactly_one_chosen_window(completed):
    table = pd.read_csv(completed["out"] / "window_comparison.csv")
    assert len(table) == 2 and table["chosen"].sum() == 1
    assert {"train_rows", "train_default_rate", "val_roc_auc", "ci_low", "ci_high", "reason"} <= set(table.columns)
    chosen = table.loc[table["chosen"], "window_start"].item()
    assert chosen == completed["record"]["chosen_window"]


def test_auc_differences_exclude_the_baseline_and_include_the_gbm(completed):
    table = pd.read_csv(completed["out"] / "auc_differences.csv")
    assert "compact" not in set(table["model"]) and "lightgbm_full" in set(table["model"])
    assert (table["ci_low"] <= table["ci_high"]).all()


def test_report_tables_have_expected_shape(completed):
    out = completed["out"]
    assert pd.read_csv(out / "calibration_choice.csv")["chosen"].sum() == 3
    assert set(pd.read_csv(out / "incremental_value.csv")["candidate"]) == set(select.DEPLOYABLE)
    fair = pd.read_csv(out / "fairness.csv")
    assert set(fair["candidate"]) == set(select.FAIRNESS_CANDIDATES)
    psi = pd.read_csv(out / "psi_validation.csv")
    assert set(psi.loc[psi["kind"] == "score", "name"]) == set(select.DEPLOYABLE)
    assert (psi["kind"] == "input").any()
    counts = pd.read_csv(out / "population_counts.csv").set_index("name")["value"]
    assert counts["train"] > 0 and 0 < counts["validation_default_rate"] < 1


def test_skip_gbm_omits_the_lightgbm_row(setup):
    record = select.run_selection(setup["config"], setup["out"], setup["cache"], True, skip_gbm=True)
    assert record["gbm_settings"] is None
    assert "lightgbm_full" not in record["validation_auc"]
    assert not (setup["out"] / "gbm_grid.csv").exists()


def test_selection_never_builds_the_test_blocks(setup, monkeypatch):
    seen = []
    real = select.prepare_populations

    def spy(raw, config, **kwargs):
        seen.append(kwargs)
        return real(raw, config, **kwargs)

    monkeypatch.setattr(select, "prepare_populations", spy)
    select.run_selection(setup["config"], setup["out"], setup["cache"], True, skip_gbm=True)
    assert seen == [{"include_test": False}]
    pops = pd.read_pickle(setup["cache"] / select.CACHE_FILE)
    assert pops.test is None and pops.secondary is None


def test_module_source_never_enables_the_test_blocks():
    for module in (select, __import__("src.pipeline.select_reports", fromlist=["x"])):
        source = inspect.getsource(module)
        assert "include_test=True" not in source
        assert "pops.test" not in source and "pops.secondary" not in source


def test_second_run_reuses_the_cache_and_no_cache_forces_a_reload(setup):
    select.run_selection(setup["config"], setup["out"], setup["cache"], True, skip_gbm=True)
    assert setup["calls"] == [True]
    second = select.run_selection(setup["config"], setup["out"], setup["cache"], True, skip_gbm=True)
    assert setup["calls"] == [True] and second["populations_from_cache"] is True
    third = select.run_selection(setup["config"], setup["out"], setup["cache"], False, skip_gbm=True)
    assert setup["calls"] == [True, True] and third["populations_from_cache"] is False


def test_cache_is_rebuilt_when_the_raw_file_changes(setup):
    config = load_config(setup["config"])
    select.load_or_build_populations(config, setup["cache"], True)
    setup["raw_file"].write_text("synthetic, changed\n", encoding="utf-8")
    _, from_cache = select.load_or_build_populations(config, setup["cache"], True)
    assert from_cache is False and len(setup["calls"]) == 2


def test_cache_key_changes_with_a_population_config_section():
    config = load_config()
    changed = {**config, "split": {**config["split"], "validation_year": 2014}}
    assert select.config_sections_sha256(config) != select.config_sections_sha256(changed)
    untouched = {**config, "monitoring": {"psi_bins": 3}}
    assert select.config_sections_sha256(config) == select.config_sections_sha256(untouched)


def test_compare_windows_rejects_other_than_two_starts(raw):
    config = load_config()
    config["application_model"] = {**config["application_model"], "training_window_starts": ["2007-06"]}
    pops = prepare_populations(raw, config)
    with pytest.raises(ValueError, match="exactly two"):
        select.compare_windows(pops, config)


def test_score_legacy_skips_with_a_warning_when_artifacts_are_missing(setup, caplog):
    config = load_config(setup["config"])
    with caplog.at_level("WARNING"):
        assert select.score_legacy(pd.DataFrame(), config) is None
    assert "legacy reference skipped" in caplog.text


def test_score_legacy_scores_validation_with_saved_artifacts(setup, tmp_path, raw):
    config = load_config(setup["config"])
    pops = prepare_populations(raw, config)
    woe_map, _ = fit_woe(pops.train[["fico_score", "dti", "target"]], {"woe": {**config["woe"], "iv_drop_threshold": -np.inf}}, pops.dtype_map)
    x = transform(pops.train, woe_map)
    model = LogisticRegression().fit(x, pops.train["target"])
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    save_model({"model": model, "feature_columns": list(x.columns)}, models_dir / select.LEGACY_MODEL)
    save_woe_map(woe_map, models_dir / select.LEGACY_WOE)
    config["paths"]["models_dir"] = str(models_dir)
    pred, n_inputs = select.score_legacy(pops.val, config)
    assert len(pred) == len(pops.val) and n_inputs == 2 and ((pred > 0) & (pred < 1)).all()


def test_legacy_reference_enters_the_candidate_table(setup, tmp_path, raw, monkeypatch):
    monkeypatch.setattr(select, "score_legacy", lambda val, config: (np.full(len(val), 0.1) + np.linspace(0, 0.01, len(val)), 5))
    select.run_selection(setup["config"], setup["out"], setup["cache"], True, skip_gbm=True)
    table = pd.read_csv(setup["out"] / "candidates_validation.csv").set_index("name")
    assert table.loc["legacy_origination_lr", "kind"] == "reference" and table.loc["legacy_origination_lr", "n_inputs"] == 5


def test_reject_compare_writes_the_comparison(setup, tmp_path, monkeypatch):
    rejected = tmp_path / "rejected.csv"
    pd.DataFrame({
        "Amount Requested": [1000, 5000, 7000], "Application Date": ["2013-05-01", "2014-06-01", "2014-07-01"],
        "Risk_Score": [600, 640, np.nan], "Debt-To-Income Ratio": ["10%", "20%", "30%"],
        "Employment Length": ["< 1 year", "10+ years", "n/a"],
    }).to_csv(rejected, index=False)
    config = load_config(setup["config"])
    config["paths"]["raw_data_rejected"] = str(rejected)
    import yaml
    setup["config"].write_text(yaml.safe_dump(config), encoding="utf-8")
    path = select.run_reject_compare(setup["config"], setup["out"])
    table = pd.read_csv(path).set_index("year")
    assert {2013, 2014} <= set(table.index) and "approval_rate" in table.columns
    assert table.loc[2014, "n_rejected"] == 2


def test_cli_defaults_to_run_and_prints_a_summary(setup, capsys):
    argv = ["--config", str(setup["config"]), "--out", str(setup["out"]), "--cache-dir", str(setup["cache"]), "--skip-gbm"]
    assert select.main(argv) == 0
    text = capsys.readouterr().out
    assert "chosen training window" in text and "calibration compact" in text and "validation AUC" in text


def test_cli_reject_compare_subcommand(setup, monkeypatch, capsys):
    monkeypatch.setattr(select, "run_reject_compare", lambda config, out: Path(out) / "accepted_vs_rejected.csv")
    assert select.main(["reject-compare", "--config", str(setup["config"]), "--out", str(setup["out"])]) == 0
    assert "accepted_vs_rejected.csv" in capsys.readouterr().out


def test_git_state_reports_a_sha_in_a_repository():
    state = select.git_state()
    assert state["git_sha"] is None or len(state["git_sha"]) == 40


def test_train_gbm_default_grid_is_unchanged():
    assert len(gbm_module.default_settings_grid()) == (
        len(gbm_module.LEARNING_RATE_GRID) * len(gbm_module.MAX_DEPTH_GRID) * len(gbm_module.MIN_CHILD_SAMPLES_GRID)
    ) == 90


def test_tune_gbm_without_settings_list_uses_the_full_grid(monkeypatch):
    captured = {}
    monkeypatch.setattr(gbm_module, "_run", lambda train, val, dtype_map, keep, settings: captured.setdefault("n", len(settings)))
    gbm_module.tune_gbm(None, None)
    assert captured["n"] == 90


def test_tune_gbm_and_train_gbm_accept_an_explicit_settings_list(raw):
    config = load_config()
    pops = prepare_populations(raw, config)
    cols = ["fico_score", "dti", "purpose"]
    settings = [{"learning_rate": 0.2, "max_depth": 2, "min_child_samples": 50}]
    best = gbm_module.tune_gbm(pops.train, pops.val, pops.dtype_map, cols, settings)
    assert len(best["grid"]) == 1
    result = gbm_module.train_gbm(pops.train, pops.val, pops.dtype_map, cols, settings)
    assert result["hyperparams"]["max_depth"] == 2 and len(result["grid"]) == 1


def test_select_and_finalize_fit_benchmarks_with_the_same_woe_settings(monkeypatch):
    """Both paths go through one helper, so the settings handed to fit_benchmark are identical."""
    from src.pipeline import candidates, frozen_models, select

    seen = []

    def spy(train, val, columns, woe_settings, **kwargs):
        seen.append((tuple(columns), dict(woe_settings), kwargs["c"], kwargs["seed"]))
        return {"val_pred": np.array([0.1, 0.2]), "feature_columns": [], "woe_map": {}, "model": None,
                "reference_woe": {}}

    monkeypatch.setattr(candidates, "fit_benchmark", spy)
    config = {"woe": {"n_initial_bins": 10, "min_bin_population_pct": 0.05, "iv_drop_threshold": 0.02, "extra": 1},
              "model_selection": {"seed": 7, "benchmarks": {"b": ["grade"]}}}
    pops = type("P", (), {"val": None, "dtype_map": {}})()

    select.fit_benchmarks(None, pops, config)
    first = list(seen)
    seen.clear()
    candidates.fit_benchmark_models(None, None, {}, config)

    assert first == seen == [(("grade",), {"n_initial_bins": 10, "min_bin_population_pct": 0.05}, 1.0, 7)]
    assert frozen_models.fit_benchmark_models is candidates.fit_benchmark_models
