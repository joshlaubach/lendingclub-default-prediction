"""Final export of the deployed application-stage model (M2).

    python -m src.pipeline.finalize [--config config/config.yaml] [--models-dir models]
                                    [--out reports/metrics/m2]

Run after the owner has set `final_model` in the config. The CLI fits the deployed WOE
logistic regression on the chosen training window, fits the validation calibrator, exports
the JSON artifact and manifest, proves that the serving scorer reproduces scikit-learn to
1e-9, and fits the frozen comparison models for the test evaluation. It builds train and
validation only: `prepare_populations` is called with include_test=False, so no test
block is read here (CLAUDE.md section 3).
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.leakage_audit import restrict_training_window
from src.data.load_data import PROJECT_ROOT, load_accepted_loans, load_config
from src.models.artifact_io import save_pickle
from src.models.calibration import METHODS, apply_calibration
from src.models.metrics import score_metrics
from src.pipeline.candidates import candidate_columns, fit_woe_lr, iv_threshold_for, score_logit
from src.pipeline.export_utils import (
    PipelineError, clean_json, config_sha256, git_state, population_config_sha256, raw_data_sha256,
    score_with_artifact, utc_now,
)
from src.pipeline.frozen_models import (
    COMPACT_SETS, DEPLOYED, fit_calibration, fit_combiners, fit_comparison_models, lr_entry,
)
from src.pipeline.prepare import file_sha256, prepare_populations
from src.serving.export import export_lr_artifact, write_artifact
from src.serving.scorer import ArtifactScorer

logger = logging.getLogger(__name__)

OBJECTIVE = "probability of charge-off within 24 months of issue, application stage"
COMPARISON_FILE = "comparison_models.pkl"
PARITY_MAX_ROWS = 20_000
PARITY_SEED = 42
PARITY_TOLERANCE = 1e-9
LOW_PERCENTILE, HIGH_PERCENTILE = 0.5, 99.5
INCREMENTAL_BASE_KEY = "incremental_base_column"
VERSION_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
WINDOW_PATTERN = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")
FINAL_KEYS = ("version", "feature_set", "training_window_start", "calibration")


def validate_final_model(config: dict) -> dict:
    """The `final_model` section, refused unless every value is set and valid."""
    final = config.get("final_model") or {}
    unset = [k for k in FINAL_KEYS if final.get(k) is None]
    if unset:
        raise PipelineError(f"final_model has unset values: {unset}. The owner sets them at the M2 gate.")
    if not VERSION_PATTERN.match(str(final["version"])):
        raise PipelineError(f"final_model.version {final['version']!r} is not a safe directory name")
    if final["feature_set"] not in COMPACT_SETS:
        raise PipelineError(f"final_model.feature_set must be one of {COMPACT_SETS}")
    starts = config["application_model"]["training_window_starts"]
    if not WINDOW_PATTERN.match(str(final["training_window_start"])) or final["training_window_start"] not in starts:
        raise PipelineError(f"final_model.training_window_start must be one of {starts}")
    if final["calibration"] not in METHODS:
        raise PipelineError(f"final_model.calibration must be one of {METHODS}")
    return {k: final[k] for k in FINAL_KEYS}


def _share(series: pd.Series) -> float:
    return float(series.isna().mean())


def build_input_schema(woe_map: dict, raw_inputs: list[str], train: pd.DataFrame) -> dict:
    """Per raw input, what the API (M3) validates against, from the training window."""
    schema = {}
    for name in raw_inputs:
        col = train[name]
        if name in woe_map["numeric"]:
            values = col.dropna().astype(float)
            has_values = len(values) > 0
            schema[name] = {
                "type": "numeric",
                "percentile_0_5": float(np.percentile(values, LOW_PERCENTILE)) if has_values else None,
                "percentile_99_5": float(np.percentile(values, HIGH_PERCENTILE)) if has_values else None,
                "min": float(values.min()) if has_values else None,
                "max": float(values.max()) if has_values else None,
                "missing_share": _share(col),
            }
        else:
            categories = woe_map["categorical"][name]["category_to_bin"]
            schema[name] = {
                "type": "categorical",
                "categories": sorted(str(c) for c in categories),
                "missing_share": _share(col),
            }
    return schema


def _window_end(train: pd.DataFrame) -> str:
    return train["issue_d_parsed"].max().strftime("%Y-%m")


def _run_parity(artifact_dir: Path, fitted: dict, calibration: dict, val: pd.DataFrame,
                raw_inputs: list[str]) -> dict:
    """Serving scorer versus scikit-learn on a fixed-seed validation sample."""
    sample = val.sample(n=min(len(val), PARITY_MAX_ROWS), random_state=PARITY_SEED)
    scorer = ArtifactScorer.from_dir(artifact_dir)
    served = score_with_artifact(scorer, sample, raw_inputs)
    reference = apply_calibration(score_logit(fitted, sample), calibration)
    max_diff = float(np.max(np.abs(served - reference)))
    return {
        "n_rows": int(len(sample)), "max_abs_diff": max_diff,
        "tolerance": PARITY_TOLERANCE, "pass": bool(max_diff <= PARITY_TOLERANCE),
    }


def _metadata(final: dict, config_path: Path, config: dict, fitted: dict, calibration: dict,
              train: pd.DataFrame, val_metrics: dict) -> dict:
    return {
        "version": final["version"],
        "objective": OBJECTIVE,
        "feature_set": final["feature_set"],
        "training_window_start": final["training_window_start"],
        "training_window_end": _window_end(train),
        "C": float(fitted["C"]),
        "calibration": calibration,
        "train_rows": int(len(train)),
        "train_default_rate": float(train["target"].mean()),
        "validation_metrics": val_metrics,
        **git_state(),
        "config_sha256": config_sha256(config_path),
        "population_config_sha256": population_config_sha256(config),
        "raw_data_sha256": raw_data_sha256(config),
        "created_utc": utc_now(),
    }


def _fit_deployed(train: pd.DataFrame, val: pd.DataFrame, dtype_map: dict, config: dict, final: dict):
    columns = candidate_columns(final["feature_set"], train, config, dtype_map)
    iv = iv_threshold_for(final["feature_set"], config)
    fitted = fit_woe_lr(train, val, columns, dtype_map, config, iv_threshold=iv)
    calibration = fit_calibration(final["calibration"], val["target"], fitted["val_logit"])
    return fitted, calibration


def _load_splits(config: dict, final: dict):
    """Train (restricted to the chosen window) and validation. No test block is built."""
    raw = load_accepted_loans(config, downcast=True)
    pops = prepare_populations(raw, config, include_test=False)
    train = restrict_training_window(pops.train, final["training_window_start"])
    if train["target"].nunique() < 2 or pops.val["target"].nunique() < 2:
        raise PipelineError("training window or validation split lacks one of the two classes")
    return train, pops.val, pops.dtype_map


def _frozen_objects(final: dict, config: dict, fitted: dict, calibration: dict, train: pd.DataFrame,
                    val: pd.DataFrame, dtype_map: dict, raw_inputs: list[str], val_pd: np.ndarray):
    """The pickled comparison models and combiners, plus the calibrated validation PDs of the rest."""
    entries, comparison_val_pds = fit_comparison_models(
        train, val, dtype_map, config, deployed_feature_set=final["feature_set"], method=final["calibration"],
    )
    base_col = config["model_selection"][INCREMENTAL_BASE_KEY]
    numeric_inputs = [c for c in raw_inputs if c in fitted["woe_map"]["numeric"]]
    frozen = {
        "version": final["version"],
        "models": {DEPLOYED: lr_entry(fitted, calibration), **entries},
        "combiners": fit_combiners(val, fitted["val_logit"], base_col),
        "val_scores": val_pd,
        "val_inputs": val[numeric_inputs].reset_index(drop=True),
        "raw_inputs": raw_inputs,
    }
    return frozen, comparison_val_pds


def _write_artifact(artifact_dir: Path, frozen: dict, fitted: dict, calibration: dict, metadata: dict,
                    manifest_metadata: dict, val: pd.DataFrame, raw_inputs: list[str]) -> tuple[dict, dict]:
    """Write the pickle, artifact and manifest, then run parity. Removes the directory on any failure."""
    try:
        artifact_dir.mkdir(parents=True)
        save_pickle(frozen, artifact_dir / COMPARISON_FILE)
        manifest_metadata["comparison_models_sha256"] = file_sha256(artifact_dir / COMPARISON_FILE)
        artifact = export_lr_artifact(
            fitted["woe_map"], fitted["model"], fitted["feature_columns"],
            reference_woe=fitted["reference_woe"], calibration=calibration, metadata=metadata,
        )
        manifest = write_artifact(artifact, artifact_dir, metadata=manifest_metadata)
        parity = _run_parity(artifact_dir, fitted, calibration, val, raw_inputs)
    except Exception:
        shutil.rmtree(artifact_dir, ignore_errors=True)
        raise
    return manifest, parity


def _build_summary(manifest_metadata: dict, manifest: dict, parity: dict, artifact_dir: Path,
                   raw_inputs: list[str], val: pd.DataFrame, val_metrics: dict, comparison_validation: dict) -> dict:
    return {
        **{k: manifest_metadata[k] for k in (
            "version", "objective", "feature_set", "training_window_start", "training_window_end", "C",
            "calibration", "train_rows", "train_default_rate", "git_sha", "git_dirty", "config_sha256",
            "raw_data_sha256", "created_utc",
        )},
        "raw_inputs": raw_inputs,
        "validation_rows": int(len(val)),
        "validation_default_rate": float(val["target"].mean()),
        "validation_metrics": val_metrics,
        "comparison_validation_metrics": comparison_validation,
        "parity": parity,
        "artifact_sha256": manifest["files"]["artifact.json"],
        "comparison_models_sha256": manifest_metadata["comparison_models_sha256"],
        "artifact_dir": str(artifact_dir),
    }


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(clean_json(payload), indent=2), encoding="utf-8")


def run_finalize(config: dict, *, config_path: str | Path, models_dir: str | Path = "models",
                 out_dir: str | Path = "reports/metrics/m2") -> dict:
    """Fit, export, check parity and freeze the comparison models. Returns the summary."""
    final = validate_final_model(config)
    config_path, out_dir = Path(config_path), Path(out_dir)
    artifact_dir = Path(models_dir) / final["version"]
    if artifact_dir.exists():
        raise PipelineError(f"{artifact_dir} already exists; choose a new final_model.version")

    train, val, dtype_map = _load_splits(config, final)
    fitted, calibration = _fit_deployed(train, val, dtype_map, config, final)
    val_pd = apply_calibration(fitted["val_logit"], calibration)
    val_metrics = score_metrics(val["target"], val_pd)
    raw_inputs = [c[: -len("_woe")] for c in fitted["feature_columns"]]
    schema = build_input_schema(fitted["woe_map"], raw_inputs, train)
    frozen, comparison_val_pds = _frozen_objects(
        final, config, fitted, calibration, train, val, dtype_map, raw_inputs, val_pd)

    metadata = clean_json({
        **_metadata(final, config_path, config, fitted, calibration, train, val_metrics), "input_schema": schema,
    })
    manifest_metadata = {k: v for k, v in metadata.items() if k != "input_schema"}
    manifest, parity = _write_artifact(
        artifact_dir, frozen, fitted, calibration, metadata, manifest_metadata, val, raw_inputs)

    out_dir.mkdir(parents=True, exist_ok=True)
    _write_json(out_dir / "parity.json", parity)
    if not parity["pass"]:
        shutil.rmtree(artifact_dir, ignore_errors=True)
        raise PipelineError(f"parity failed: max abs PD difference {parity['max_abs_diff']:.3e} > {PARITY_TOLERANCE}")

    comparison_validation = {
        name: score_metrics(val["target"], pd_) for name, pd_ in {DEPLOYED: val_pd, **comparison_val_pds}.items()
    }
    summary = _build_summary(manifest_metadata, manifest, parity, artifact_dir, raw_inputs, val, val_metrics,
                             comparison_validation)
    _write_json(out_dir / "final_model_summary.json", summary)
    logger.info("exported %s to %s", final["version"], artifact_dir)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(PROJECT_ROOT / "config" / "config.yaml"))
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--out", default="reports/metrics/m2")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        summary = run_finalize(load_config(args.config), config_path=args.config,
                               models_dir=args.models_dir, out_dir=args.out)
    except PipelineError as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    m = summary["validation_metrics"]
    print(f"exported {summary['version']} ({summary['feature_set']}, window from "
          f"{summary['training_window_start']}, calibration {summary['calibration']['method']})")
    print(f"validation AUC {m['roc_auc']:.4f}, Brier {m['brier']:.4f}, "
          f"calibration slope {m['calibration_slope']:.3f}, rows {summary['validation_rows']}")
    print(f"parity: max abs diff {summary['parity']['max_abs_diff']:.2e} over {summary['parity']['n_rows']} rows")
    print(f"artifact: {summary['artifact_dir']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
