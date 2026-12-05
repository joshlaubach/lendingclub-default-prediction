import json
import pickle

import numpy as np
import pandas as pd
import pytest

from src.pipeline import finalize
from src.pipeline.export_utils import PipelineError, clean_json, frame_to_records
from src.pipeline.finalize import build_input_schema, main, run_finalize, validate_final_model
from src.pipeline.frozen_models import DEPLOYED, combiner_predictions, fit_calibration
from src.serving.export import verify_manifest
from src.serving.scorer import ArtifactScorer
from tests.conftest import build_env

CASES = [
    ("none", "compact", "2007-06"),
    ("intercept_shift", "compact_no_home", "2012-07"),
    ("platt", "compact", "2007-06"),
]


def _run(env):
    return run_finalize(env.config, config_path=env.config_path, models_dir=env.models_dir, out_dir=env.out_dir)


@pytest.mark.parametrize("calibration,feature_set,window", CASES)
def test_calibration_methods_round_trip_through_the_artifact(
    tmp_path, monkeypatch, capsys, calibration, feature_set, window
):
    env = build_env(tmp_path, monkeypatch, {
        "calibration": calibration, "feature_set": feature_set, "training_window_start": window,
    })
    code = main(["--config", str(env.config_path), "--models-dir", str(env.models_dir), "--out", str(env.out_dir)])

    assert code == 0
    assert "exported pd-test-v1" in capsys.readouterr().out
    artifact_dir = env.models_dir / "pd-test-v1"
    verify_manifest(artifact_dir)
    scorer = ArtifactScorer.from_dir(artifact_dir)
    assert scorer.calibration["method"] == calibration

    parity = json.loads((env.out_dir / "parity.json").read_text())
    assert parity["pass"] is True and parity["max_abs_diff"] <= 1e-9 and parity["n_rows"] > 0

    artifact = json.loads((artifact_dir / "artifact.json").read_text())
    meta = artifact["metadata"]
    assert meta["feature_set"] == feature_set and meta["training_window_start"] == window
    assert meta["objective"].startswith("probability of charge-off within 24 months")
    assert set(meta["input_schema"]) == {f["name"] for f in artifact["features"]}
    assert "input_schema" not in json.loads((artifact_dir / "manifest.json").read_text())["metadata"]


def test_summary_is_nan_free_and_names_every_comparison_model(pipeline_env):
    summary = _run(pipeline_env)

    text = (pipeline_env.out_dir / "final_model_summary.json").read_text()
    json.loads(text, parse_constant=lambda c: pytest.fail(f"non-finite constant {c} in JSON"))
    names = set(summary["comparison_validation_metrics"])
    assert names == {DEPLOYED, "compact_no_home", "full", "pricing_aware", "grade_only",
                     "sub_grade_int_rate", "fico_only", "lightgbm_full"}
    assert summary["validation_metrics"]["roc_auc"] > 0.5
    assert 0.0 < summary["train_default_rate"] < 1.0


def test_comparison_pickle_is_hashed_in_the_manifest_and_holds_frozen_objects(pipeline_env):
    summary = _run(pipeline_env)

    artifact_dir = pipeline_env.models_dir / "pd-test-v1"
    manifest = json.loads((artifact_dir / "manifest.json").read_text())
    assert manifest["metadata"]["comparison_models_sha256"] == summary["comparison_models_sha256"]
    with open(artifact_dir / "comparison_models.pkl", "rb") as f:
        frozen = pickle.load(f)
    assert {"models", "combiners", "val_scores", "val_inputs", "raw_inputs"} <= set(frozen)
    assert frozen["models"]["lightgbm_full"]["kind"] == "gbm"
    assert len(frozen["val_scores"]) == summary["validation_rows"]
    val_like = pipeline_env.raw.head(50).assign(target=0)
    base, combined = combiner_predictions(frozen["combiners"], val_like, np.zeros(50))
    assert base.shape == combined.shape == (50,)


def test_refuses_while_final_model_is_null(tmp_path, monkeypatch, capsys):
    env = build_env(tmp_path, monkeypatch, None)

    with pytest.raises(PipelineError, match="unset"):
        _run(env)
    assert main(["--config", str(env.config_path), "--models-dir", str(env.models_dir)]) == 1
    assert "unset" in capsys.readouterr().err
    assert not env.models_dir.exists()


def test_refuses_to_overwrite_an_existing_version(pipeline_env):
    (pipeline_env.models_dir / "pd-test-v1").mkdir(parents=True)

    with pytest.raises(PipelineError, match="already exists"):
        _run(pipeline_env)


def test_prepare_populations_is_called_without_the_test_blocks(pipeline_env, monkeypatch):
    calls = []
    real = finalize.prepare_populations

    def spy(raw, config, **kwargs):
        calls.append(kwargs)
        return real(raw, config, **kwargs)

    monkeypatch.setattr(finalize, "prepare_populations", spy)
    _run(pipeline_env)

    assert calls == [{"include_test": False}]


def test_parity_failure_removes_the_artifact(pipeline_env, monkeypatch):
    failing = {"n_rows": 1, "max_abs_diff": 1.0, "tolerance": 1e-9, "pass": False}
    monkeypatch.setattr(finalize, "_run_parity", lambda *a, **k: failing)

    with pytest.raises(PipelineError, match="parity failed"):
        _run(pipeline_env)
    assert not (pipeline_env.models_dir / "pd-test-v1").exists()
    assert json.loads((pipeline_env.out_dir / "parity.json").read_text())["pass"] is False


def test_an_export_error_removes_the_partial_directory(pipeline_env, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr(finalize, "write_artifact", boom)

    with pytest.raises(RuntimeError, match="disk full"):
        _run(pipeline_env)
    assert not (pipeline_env.models_dir / "pd-test-v1").exists()


def test_a_single_class_validation_split_is_refused(pipeline_env, monkeypatch):
    real = finalize.prepare_populations

    def one_class(raw, config, **kwargs):
        pops = real(raw, config, **kwargs)
        return type(pops)(**{**pops.__dict__, "val": pops.val.assign(target=0)})

    monkeypatch.setattr(finalize, "prepare_populations", one_class)

    with pytest.raises(PipelineError, match="lacks one of the two classes"):
        _run(pipeline_env)


@pytest.mark.parametrize("key,value", [
    ("version", "../escape"), ("version", ""), ("feature_set", "full"),
    ("training_window_start", "2013-01"), ("training_window_start", "June 2007"), ("calibration", "isotonic"),
])
def test_final_model_values_are_validated(config, key, value):
    config = {**config, "final_model": {
        "version": "v1", "feature_set": "compact", "training_window_start": "2007-06",
        "calibration": "none", **{key: value},
    }}

    with pytest.raises(PipelineError):
        validate_final_model(config)


def test_input_schema_describes_numeric_and_categorical_inputs():
    train = pd.DataFrame({
        "x": np.arange(1000, dtype=float), "empty": [np.nan] * 1000,
        "c": ["a", "b"] * 499 + [None, None],
    })
    woe_map = {
        "numeric": {"x": {}, "empty": {}},
        "categorical": {"c": {"category_to_bin": {"a": "a", "b": "__OTHER__"}}},
    }

    schema = build_input_schema(woe_map, ["x", "empty", "c"], train)

    assert schema["x"]["percentile_0_5"] == pytest.approx(4.995)
    assert schema["x"]["percentile_99_5"] == pytest.approx(994.005)
    assert (schema["x"]["min"], schema["x"]["max"], schema["x"]["missing_share"]) == (0.0, 999.0, 0.0)
    assert schema["empty"]["min"] is None and schema["empty"]["missing_share"] == 1.0
    assert schema["c"] == {"type": "categorical", "categories": ["a", "b"], "missing_share": 0.002}


def test_fit_calibration_rejects_an_unknown_method():
    with pytest.raises(ValueError, match="unknown calibration"):
        fit_calibration("isotonic", [0, 1], [0.0, 1.0])


def test_clean_json_and_records_handle_missing_markers():
    frame = pd.DataFrame({"a": np.array([1.5, np.nan], dtype="float32"), "b": ["x", None], "c": pd.array([1, pd.NA], dtype="Int64")})

    assert frame_to_records(frame, ["a", "b", "c"]) == [{"a": 1.5, "b": "x", "c": 1}, {"a": None, "b": None, "c": None}]
    cleaned = clean_json({"n": np.int64(3), "f": np.float32(np.inf), "ok": np.bool_(True),
                          "t": pd.Timestamp("2016-01-01"), "na": pd.NA, "l": (np.float64(1.0), float("nan"))})
    assert cleaned == {"n": 3, "f": None, "ok": True, "t": "2016-01-01T00:00:00", "na": None, "l": [1.0, None]}
