import json
import shutil
from dataclasses import replace

import pandas as pd
import pytest
import yaml

from src.pipeline import evaluate_test
from src.pipeline.evaluate_test import main, run_evaluation
from src.pipeline.export_utils import PipelineError
from src.pipeline.finalize import run_finalize
from tests.conftest import build_env

BLOCKS = ("primary", "secondary")
STEMS = ("metrics", "metric_intervals", "paired_differences", "calibration_deciles",
         "incremental", "fairness", "psi")


@pytest.fixture(scope="module")
def evaluated(tmp_path_factory):
    """Finalize once, then score both blocks once (the real workflow, on synthetic data)."""
    mp = pytest.MonkeyPatch()
    env = build_env(tmp_path_factory.mktemp("evaluate"), mp, {"calibration": "platt"})
    run_finalize(env.config, config_path=env.config_path, models_dir=env.models_dir, out_dir=env.out_dir)
    artifact = env.models_dir / "pd-test-v1"
    out = env.out_dir / "test"
    summary = run_evaluation(artifact, config_path=env.config_path, out_dir=out, confirm_frozen=True,
                             ledger_dir=env.out_dir / "ledger")
    yield env, artifact, out, summary
    mp.undo()


def _fresh_out(evaluated, tmp_path):
    env, artifact, out, _ = evaluated
    copy = tmp_path / "out"
    shutil.copytree(out, copy)
    return env, artifact, copy


def test_writes_every_output_for_both_blocks(evaluated):
    _, _, out, _ = evaluated

    for block in BLOCKS:
        for stem in STEMS:
            frame = pd.read_csv(out / f"{stem}_{block}.csv")
            assert len(frame) > 0, f"{stem}_{block}.csv is empty"
    assert (out / "test_evaluation.json").is_file()


def test_evaluation_json_parses_and_records_provenance(evaluated):
    env, artifact, out, summary = evaluated

    parsed = json.loads((out / "test_evaluation.json").read_text(),
                        parse_constant=lambda c: pytest.fail(f"non-finite constant {c}"))
    manifest = json.loads((artifact / "manifest.json").read_text())
    assert parsed["artifact_sha256"] == manifest["files"]["artifact.json"]
    assert len(parsed["raw_data_sha256"]) == len(parsed["config_sha256"]) == 64
    assert parsed["git_sha"] and parsed["evaluated_utc"]
    assert any("0-month maturity buffer" in n and "ADR-007" in n for n in parsed["notes"])
    for block in BLOCKS:
        assert parsed["blocks"][block]["rows"] > 100
        assert 0.0 < parsed["blocks"][block]["default_rate"] < 1.0
    assert parsed["blocks"]["primary"]["issue_month_max"] <= "2016-06"
    assert parsed["blocks"]["secondary"]["issue_month_min"] >= "2016-07"


def test_metrics_cover_every_model_and_match_the_json(evaluated):
    _, _, out, summary = evaluated

    metrics = pd.read_csv(out / "metrics_primary.csv").set_index("model")
    assert set(metrics.index) == {"deployed", "compact_no_home", "full", "pricing_aware", "grade_only",
                                  "sub_grade_int_rate", "fico_only", "lightgbm_full"}
    assert metrics.loc["deployed", "roc_auc"] == pytest.approx(summary["blocks"]["primary"]["deployed_metrics"]["roc_auc"])
    paired = pd.read_csv(out / "paired_differences_primary.csv")
    assert set(paired["baseline"]) == set(metrics.index) - {"deployed"}
    assert set(paired["metric"]) == {"auc", "ks", "brier"}
    assert (paired["ci_low"] <= paired["ci_high"]).all()


def test_incremental_fairness_and_psi_tables_are_complete(evaluated):
    _, _, out, _ = evaluated

    inc = pd.read_csv(out / "incremental_secondary.csv").iloc[0]
    assert inc["base_column"] == "sub_grade" and inc["in_sample_df"] == 1
    assert inc["ci_low"] <= inc["auc_gain"] <= inc["ci_high"]
    fair = pd.read_csv(out / "fairness_primary.csv")
    assert set(fair["group_type"]) == {"home_ownership", "region"}
    assert set(fair["approval_rate_target"]) == {0.7, 0.8, 0.9}
    psi = pd.read_csv(out / "psi_primary.csv")
    assert "deployed_score" in set(psi["variable"]) and psi["psi"].notna().all()


def test_requires_confirm_frozen(evaluated, tmp_path, capsys):
    env, artifact, _, _ = evaluated

    with pytest.raises(PipelineError, match="confirm-frozen"):
        run_evaluation(artifact, config_path=env.config_path, out_dir=tmp_path / "o", confirm_frozen=False,
                       ledger_dir=tmp_path / "ledger")
    code = main(["--artifact", str(artifact), "--config", str(env.config_path), "--out", str(tmp_path / "o")])
    assert code == 1 and "confirm-frozen" in capsys.readouterr().err
    assert not (tmp_path / "o").exists()


def test_refuses_a_tampered_artifact(evaluated, tmp_path):
    env, artifact, _, _ = evaluated
    copy = tmp_path / "pd-test-v1"
    shutil.copytree(artifact, copy)
    path = copy / "artifact.json"
    path.write_text(path.read_text().replace('"intercept"', '"intercept_"', 1), encoding="utf-8")

    with pytest.raises(PipelineError, match="verification failed"):
        run_evaluation(copy, config_path=env.config_path, out_dir=tmp_path / "o", confirm_frozen=True,
                       ledger_dir=tmp_path / "ledger")


def test_refuses_a_tampered_comparison_pickle(evaluated, tmp_path):
    env, artifact, _, _ = evaluated
    copy = tmp_path / "pd-test-v1"
    shutil.copytree(artifact, copy)
    with open(copy / "comparison_models.pkl", "ab") as f:
        f.write(b"x")

    with pytest.raises(PipelineError, match="comparison_models.pkl"):
        run_evaluation(copy, config_path=env.config_path, out_dir=tmp_path / "o", confirm_frozen=True,
                       ledger_dir=tmp_path / "ledger")


def test_refuses_when_the_config_differs_from_the_artifact(evaluated, tmp_path):
    env, artifact, _, _ = evaluated
    config = yaml.safe_load(env.config_path.read_text())
    config["final_model"]["calibration"] = "none"
    other = tmp_path / "other.yaml"
    other.write_text(yaml.safe_dump(config), encoding="utf-8")

    with pytest.raises(PipelineError, match="calibration"):
        run_evaluation(artifact, config_path=other, out_dir=tmp_path / "o", confirm_frozen=True,
                       ledger_dir=tmp_path / "ledger")


def _ledger_rows(ledger):
    return pd.read_csv(ledger / "attempt_log.csv")


def test_second_run_needs_a_reason_and_goes_to_a_new_folder(evaluated, tmp_path):
    env, artifact, out = _fresh_out(evaluated, tmp_path)
    ledger = tmp_path / "ledger"
    before = (out / "test_evaluation.json").read_text()

    with pytest.raises(PipelineError, match="rerun-reason"):
        run_evaluation(artifact, config_path=env.config_path, out_dir=out, confirm_frozen=True, ledger_dir=ledger)
    assert not (ledger / "attempt_log.csv").exists() and (out / "test_evaluation.json").read_text() == before

    summary = run_evaluation(artifact, config_path=env.config_path, out_dir=out, confirm_frozen=True,
                             rerun_reason="fixed a typo in the report table", ledger_dir=ledger)
    log = _ledger_rows(ledger)
    assert log["rerun_reason"].tolist() == ["fixed a typo in the report table"]
    assert summary["rerun_reason"] == "fixed a typo in the report table"
    assert (out / "test_evaluation.json").read_text() == before
    assert (out / "attempt_2" / "test_evaluation.json").is_file()


def test_a_different_out_dir_is_still_refused_once_the_ledger_has_a_row(evaluated, tmp_path):
    env, artifact, _, _ = evaluated
    ledger = tmp_path / "ledger"
    ledger.mkdir()
    (ledger / "attempt_log.csv").write_text(
        "utc_time,git_sha,version,rerun_reason\n2026-01-01T00:00:00+00:00,abc,pd-test-v1,\n", encoding="utf-8")

    with pytest.raises(PipelineError, match="rerun-reason"):
        run_evaluation(artifact, config_path=env.config_path, out_dir=tmp_path / "elsewhere",
                       confirm_frozen=True, ledger_dir=ledger)
    assert not (tmp_path / "elsewhere").exists()
    assert len(_ledger_rows(ledger)) == 1


def test_a_retry_after_a_crashed_attempt_needs_a_reason(evaluated, tmp_path, monkeypatch):
    env, artifact, _, _ = evaluated
    ledger, out = tmp_path / "ledger", tmp_path / "o"
    real = evaluate_test.prepare_populations
    monkeypatch.setattr(evaluate_test, "prepare_populations",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("crash after reading test data")))
    with pytest.raises(RuntimeError):
        run_evaluation(artifact, config_path=env.config_path, out_dir=out, confirm_frozen=True, ledger_dir=ledger)
    assert not (out / "test_evaluation.json").exists()
    monkeypatch.setattr(evaluate_test, "prepare_populations", real)

    with pytest.raises(PipelineError, match="rerun-reason"):
        run_evaluation(artifact, config_path=env.config_path, out_dir=out, confirm_frozen=True, ledger_dir=ledger)
    run_evaluation(artifact, config_path=env.config_path, out_dir=out, confirm_frozen=True,
                   rerun_reason="first attempt crashed", ledger_dir=ledger)

    assert len(_ledger_rows(ledger)) == 2
    assert (out / "attempt_2" / "test_evaluation.json").is_file()
    assert not (out / "test_evaluation.json").exists()


def test_refuses_when_the_raw_data_differs_from_the_artifact(evaluated, tmp_path):
    env, artifact, _, _ = evaluated
    config = yaml.safe_load(env.config_path.read_text())
    other_raw = tmp_path / "other_raw.csv"
    other_raw.write_text("a different raw file\n", encoding="utf-8")
    config["paths"]["raw_data"] = str(other_raw)
    other = tmp_path / "other.yaml"
    other.write_text(yaml.safe_dump(config), encoding="utf-8")

    with pytest.raises(PipelineError, match="raw_data_sha256"):
        run_evaluation(artifact, config_path=other, out_dir=tmp_path / "o", confirm_frozen=True,
                       ledger_dir=tmp_path / "ledger")
    assert not (tmp_path / "ledger" / "attempt_log.csv").exists()


@pytest.mark.parametrize("section,key,value", [
    ("secondary_test", "maturity_buffer_months", 3),
    ("performance_window", "maturity_buffer_months", 12),
])
def test_refuses_when_a_population_section_changed(evaluated, tmp_path, section, key, value):
    env, artifact, _, _ = evaluated
    config = yaml.safe_load(env.config_path.read_text())
    config[section][key] = value
    other = tmp_path / "other.yaml"
    other.write_text(yaml.safe_dump(config), encoding="utf-8")

    with pytest.raises(PipelineError, match="population config"):
        run_evaluation(artifact, config_path=other, out_dir=tmp_path / "o", confirm_frozen=True,
                       ledger_dir=tmp_path / "ledger")


def test_an_artifact_without_a_population_hash_warns_and_proceeds(evaluated, tmp_path, caplog):
    env, artifact, _, _ = evaluated
    config = evaluate_test.load_config(env.config_path)
    frozen = evaluate_test.load_frozen(artifact, config)
    metadata = {k: v for k, v in frozen.artifact["metadata"].items() if k != "population_config_sha256"}

    with caplog.at_level("WARNING"):
        evaluate_test._check_provenance(config, metadata)

    assert "population_config_sha256" in caplog.text


def test_the_artifact_records_the_population_hash(evaluated):
    env, artifact, _, _ = evaluated
    recorded = json.loads((artifact / "artifact.json").read_text())["metadata"]["population_config_sha256"]
    assert recorded == evaluate_test.population_config_sha256(env.config)


def test_cli_prints_a_summary_for_both_blocks(evaluated, tmp_path, capsys, monkeypatch):
    env, artifact, out = _fresh_out(evaluated, tmp_path)

    monkeypatch.setattr(evaluate_test, "DEFAULT_LEDGER_DIR", tmp_path / "ledger")
    code = main(["--artifact", str(artifact), "--confirm-frozen", "--config", str(env.config_path),
                 "--out", str(out), "--rerun-reason", "cli check"])

    printed = capsys.readouterr().out
    assert code == 0 and "primary:" in printed and "secondary:" in printed
    assert (out / "attempt_2" / "test_evaluation.json").is_file()
    assert pd.read_csv(tmp_path / "ledger" / "attempt_log.csv")["rerun_reason"].tolist() == ["cli check"]


def test_reads_both_test_blocks_through_one_call(evaluated, tmp_path, monkeypatch):
    env, artifact, _, _ = evaluated
    calls = []
    real = evaluate_test.prepare_populations

    def spy(raw, config, **kwargs):
        calls.append(kwargs)
        return real(raw, config, **kwargs)

    monkeypatch.setattr(evaluate_test, "prepare_populations", spy)
    run_evaluation(artifact, config_path=env.config_path, out_dir=tmp_path / "o", confirm_frozen=True,
                       ledger_dir=tmp_path / "ledger")

    assert calls == [{"include_test": True}]


def test_a_single_class_block_is_refused(evaluated, tmp_path, monkeypatch):
    env, artifact, _, _ = evaluated
    real = evaluate_test.prepare_populations

    def one_class(raw, config, **kwargs):
        pops = real(raw, config, **kwargs)
        return replace(pops, secondary=pops.secondary.assign(target=0))

    monkeypatch.setattr(evaluate_test, "prepare_populations", one_class)

    with pytest.raises(PipelineError, match="secondary test block"):
        run_evaluation(artifact, config_path=env.config_path, out_dir=tmp_path / "o", confirm_frozen=True,
                       ledger_dir=tmp_path / "ledger")
    assert not (tmp_path / "o" / "test_evaluation.json").exists()
    # The crashed run read the test blocks, so it must still leave a record.
    attempts = pd.read_csv(tmp_path / "ledger" / "attempt_log.csv")
    assert len(attempts) == 1 and attempts.loc[0, "version"] == "pd-test-v1"


def test_refused_runs_leave_no_attempt_record(evaluated, tmp_path):
    env, artifact, _, _ = evaluated
    with pytest.raises(PipelineError):
        run_evaluation(artifact, config_path=env.config_path, out_dir=tmp_path / "o", confirm_frozen=False,
                       ledger_dir=tmp_path / "ledger")
    assert not (tmp_path / "ledger" / "attempt_log.csv").exists()


def test_serving_and_sklearn_disagreement_stops_the_run(evaluated, tmp_path, monkeypatch):
    env, artifact, _, _ = evaluated
    monkeypatch.setattr(evaluate_test, "score_with_artifact",
                        lambda scorer, df, cols: evaluate_test.score_entry(
                            evaluated_models(artifact)["deployed"], df) + 1e-6)

    with pytest.raises(PipelineError, match="differ by"):
        run_evaluation(artifact, config_path=env.config_path, out_dir=tmp_path / "o", confirm_frozen=True,
                       ledger_dir=tmp_path / "ledger")


def evaluated_models(artifact):
    return evaluate_test.load_pickle(artifact / "comparison_models.pkl")["models"]
