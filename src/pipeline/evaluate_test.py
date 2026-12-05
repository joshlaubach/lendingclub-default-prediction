"""The single evaluation of the frozen model on both test blocks (CLAUDE.md section 3, ADR-007).

    python -m src.pipeline.evaluate_test --artifact models/<version> --confirm-frozen
                                         [--config config/config.yaml]
                                         [--out reports/metrics/m2/test] [--rerun-reason TEXT]

This is the only code that reads the test blocks. It runs after the owner has frozen the
deployed model at the M2 gate. The primary block is January to June 2016 (6-month maturity
buffer). The secondary block is July to December 2016 and uses a 0-month buffer (ADR-007).
Every number comes from the frozen objects written by `src.pipeline.finalize`: nothing is
refitted or retuned here. The attempt ledger sits at a fixed place (`DEFAULT_LEDGER_DIR`),
independent of `--out`. Any later run, or a retry after a crash, needs `--rerun-reason` and
writes to `<out>/attempt_<n>/`, so earlier results are never overwritten.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.load_data import PROJECT_ROOT, load_accepted_loans, load_config
from src.fairness.disparate_impact import assign_home_ownership_group, assign_region
from src.fairness.fairness_diagnostics import rate_sweep
from src.models.artifact_io import load_pickle
from src.models.calibration import calibration_summary
from src.models.eval_diagnostics import bootstrap_draws, paired_differences, point_metrics, summarize_metrics
from src.models.incremental import nested_lr_test, paired_auc_difference
from src.models.metrics import score_metrics
from src.monitoring.psi import compute_psi
from src.pipeline.export_utils import (
    PipelineError, clean_json, config_sha256, git_state, population_config_sha256, raw_data_sha256,
    score_with_artifact, utc_now,
)
from src.pipeline.finalize import COMPARISON_FILE, FINAL_KEYS, PARITY_TOLERANCE, validate_final_model
from src.pipeline.frozen_models import DEPLOYED, combiner_predictions, dummy_frame, score_entry, score_logit_entry
from src.pipeline.prepare import file_sha256, prepare_populations
from src.serving.scorer import ARTIFACT_NAME, MANIFEST_NAME, ArtifactScorer, verify_manifest

logger = logging.getLogger(__name__)

EVALUATION_FILE = "test_evaluation.json"
DEFAULT_LEDGER_DIR = PROJECT_ROOT / "reports" / "metrics" / "m2" / "test"
# Every attempt that passes the guards is logged before the test blocks are built, so a
# run that crashes after reading test data still leaves a record (CLAUDE.md section 3).
ATTEMPT_LOG = "attempt_log.csv"
SECONDARY_NOTE = (
    "The secondary block (July to December 2016) is labeled with a 0-month maturity buffer "
    "(ADR-007), so its default rate is slightly understated against the primary block."
)


@dataclass(frozen=True)
class Frozen:
    """Everything loaded from a verified artifact directory."""

    artifact_dir: Path
    artifact: dict
    manifest: dict
    scorer: ArtifactScorer
    objects: dict


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _check_final_model(config: dict, metadata: dict) -> None:
    final = validate_final_model(config)
    recorded = {
        "version": metadata.get("version"), "feature_set": metadata.get("feature_set"),
        "training_window_start": metadata.get("training_window_start"),
        "calibration": (metadata.get("calibration") or {}).get("method"),
    }
    differing = [k for k in FINAL_KEYS if final[k] != recorded[k]]
    if differing:
        raise PipelineError(
            "config final_model does not match the artifact for: "
            + ", ".join(f"{k} (config {final[k]!r}, artifact {recorded[k]!r})" for k in differing)
        )


def _check_provenance(config: dict, metadata: dict) -> None:
    """Tie the artifact to the raw file and the population config it was fitted on."""
    if metadata.get("raw_data_sha256") != raw_data_sha256(config):
        raise PipelineError("the raw data file does not match the one the artifact was fitted on (raw_data_sha256)")
    recorded = metadata.get("population_config_sha256")
    if recorded is None:
        logger.warning("artifact %s has no population_config_sha256; population config not checked",
                       metadata.get("version"))
    elif recorded != population_config_sha256(config):
        raise PipelineError("the population config sections differ from those the artifact was fitted with")


def _prior_attempts(ledger_dir: Path) -> int:
    path = ledger_dir / ATTEMPT_LOG
    if not path.exists():
        return 0
    with open(path, newline="", encoding="utf-8") as f:
        return max(sum(1 for _ in csv.reader(f)) - 1, 0)


def _check_rerun(out_dir: Path, ledger_dir: Path, rerun_reason: str | None) -> int:
    """Refuse a repeat without a reason. Returns the number of earlier attempts."""
    prior = _prior_attempts(ledger_dir)
    scored = (out_dir / EVALUATION_FILE).exists()
    if (prior or scored) and not rerun_reason:
        raise PipelineError(
            f"the test blocks were already attempted ({prior} ledger row(s) in {ledger_dir / ATTEMPT_LOG}"
            f"{', ' + str(out_dir / EVALUATION_FILE) + ' exists' if scored else ''}). "
            "Pass --rerun-reason to run again; the reason is logged and results go to a new attempt folder."
        )
    return max(prior, 1 if scored else 0)


def _log_attempt(ledger_dir: Path, version: str, rerun_reason: str | None) -> None:
    """Append one row per attempt that is about to read the test blocks."""
    ledger_dir.mkdir(parents=True, exist_ok=True)
    log_path = ledger_dir / ATTEMPT_LOG
    is_new = not log_path.exists()
    with open(log_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(["utc_time", "git_sha", "version", "rerun_reason"])
        writer.writerow([utc_now(), git_state()["git_sha"], version, rerun_reason or ""])


def load_frozen(artifact_dir: Path, config: dict) -> Frozen:
    """Verify the artifact, check the config against it, and load the frozen objects."""
    try:
        verify_manifest(artifact_dir)
    except (ValueError, OSError) as err:
        raise PipelineError(f"artifact verification failed: {err}") from err
    artifact = _read_json(artifact_dir / ARTIFACT_NAME)
    manifest = _read_json(artifact_dir / MANIFEST_NAME)
    _check_final_model(config, artifact["metadata"])
    _check_provenance(config, artifact["metadata"])
    pickle_path = artifact_dir / COMPARISON_FILE
    expected = manifest["metadata"].get("comparison_models_sha256")
    if not pickle_path.is_file() or expected is None or file_sha256(pickle_path) != expected:
        raise PipelineError(f"{COMPARISON_FILE} is missing or does not match the manifest")
    return Frozen(artifact_dir, artifact, manifest, ArtifactScorer(artifact), load_pickle(pickle_path))


def _model_scores(frozen: Frozen, block: pd.DataFrame, served: np.ndarray) -> dict[str, np.ndarray]:
    scores = {DEPLOYED: served}
    for name, entry in frozen.objects["models"].items():
        if name != DEPLOYED:
            scores[name] = score_entry(entry, block)
    return scores


def _serve_and_check(frozen: Frozen, block: pd.DataFrame, name: str) -> tuple[np.ndarray, np.ndarray]:
    """Deployed PD from the serving path and its raw logit, after checking the sklearn path agrees."""
    entry = frozen.objects["models"][DEPLOYED]
    served = score_with_artifact(frozen.scorer, block, frozen.objects["raw_inputs"])
    logit = score_logit_entry(entry, block)
    max_diff = float(np.max(np.abs(served - score_entry(entry, block))))
    if max_diff > PARITY_TOLERANCE:
        raise PipelineError(f"serving and scikit-learn PDs differ by {max_diff:.3e} on the {name} block")
    return served, logit


def _bootstrap_tables(y: np.ndarray, scores: dict, eval_cfg: dict) -> dict[str, pd.DataFrame]:
    point = point_metrics(y, scores)
    draws = bootstrap_draws(y, scores, eval_cfg["n_bootstrap"], eval_cfg["seed"])
    conf = eval_cfg["confidence"]
    paired = [
        paired_differences(point, draws, DEPLOYED, other, conf).assign(model=DEPLOYED, baseline=other)
        for other in scores if other != DEPLOYED
    ]
    return {"intervals": summarize_metrics(point, draws, conf), "paired": pd.concat(paired, ignore_index=True)}


def _incremental_row(y: np.ndarray, block: pd.DataFrame, logit: np.ndarray, combiners: dict, eval_cfg: dict) -> pd.DataFrame:
    base_pd, combined_pd = combiner_predictions(combiners, block, logit)
    gain = paired_auc_difference(y, combined_pd, base_pd, eval_cfg["n_bootstrap"], eval_cfg["seed"], eval_cfg["confidence"])
    dummies = dummy_frame(block, combiners)
    dummies = dummies.loc[:, dummies.std() > 0]
    nested = nested_lr_test(y, dummies, logit)
    return pd.DataFrame([{
        "base_column": combiners["base_column"], "auc_base": gain["auc_b"], "auc_combined": gain["auc_a"],
        "auc_gain": gain["difference"], "ci_low": gain["ci_low"], "ci_high": gain["ci_high"],
        "confidence": gain["confidence"], **{f"in_sample_{k}": v for k, v in nested.items()},
    }])


def _fairness_table(pd_scores: np.ndarray, block: pd.DataFrame, config: dict) -> pd.DataFrame:
    ev, sel = config["evaluation"], config["model_selection"]
    groups = {
        "home_ownership": assign_home_ownership_group(block["home_ownership"]),
        "region": assign_region(block["addr_state"]),
    }
    tables = [
        rate_sweep(pd_scores, block["target"].to_numpy(), g.to_numpy(), sel["fairness_approval_rates"],
                   ev["n_bootstrap"], ev["seed"], ev["confidence"],
                   min_reference_n=int(config["fairness"]["min_reference_group_n"])).assign(group_type=kind)
        for kind, g in groups.items()
    ]
    return pd.concat(tables, ignore_index=True)


def _psi_table(frozen: Frozen, block: pd.DataFrame, served: np.ndarray, config: dict) -> pd.DataFrame:
    bins = config["monitoring"]["psi_bins"]
    threshold = config["monitoring"]["psi_alert_threshold"]
    pairs = {"deployed_score": (pd.Series(frozen.objects["val_scores"]), pd.Series(served))}
    ref_inputs = frozen.objects["val_inputs"]
    for col in ref_inputs.columns:
        pairs[col] = (ref_inputs[col], block[col].reset_index(drop=True))
    rows = []
    for name, (ref, new) in pairs.items():
        ref, new = ref.dropna().astype(float), new.dropna().astype(float)
        usable = len(ref) > 0 and len(new) > 0 and ref.nunique() > 1
        psi = compute_psi(ref, new, bins) if usable else None
        rows.append({
            "variable": name, "psi": psi, "alert": None if psi is None else bool(psi > threshold),
            "n_reference": len(ref), "n_block": len(new),
        })
    return pd.DataFrame(rows)


def _write(frame: pd.DataFrame, out_dir: Path, stem: str, block_name: str) -> None:
    frame.to_csv(out_dir / f"{stem}_{block_name}.csv", index=False)


def evaluate_block(name: str, block: pd.DataFrame, frozen: Frozen, config: dict, out_dir: Path) -> dict:
    """Score one test block with every frozen model and write its tables."""
    y = block["target"].to_numpy(dtype=int)
    served, logit = _serve_and_check(frozen, block, name)
    scores = _model_scores(frozen, block, served)
    metrics = pd.DataFrame([{"model": m, **score_metrics(y, s)} for m, s in scores.items()])
    boot = _bootstrap_tables(y, scores, config["evaluation"])
    deciles = calibration_summary(y, served, config["evaluation"]["calibration_bins"])
    incremental = _incremental_row(y, block, logit, frozen.objects["combiners"], config["evaluation"])
    outputs = {
        "metrics": metrics, "metric_intervals": boot["intervals"], "paired_differences": boot["paired"],
        "calibration_deciles": deciles, "incremental": incremental,
        "fairness": _fairness_table(served, block, config),
        "psi": _psi_table(frozen, block, served, config),
    }
    for stem, frame in outputs.items():
        _write(frame, out_dir, stem, name)
    return {
        "rows": int(len(y)), "default_rate": float(y.mean()),
        "issue_month_min": block["issue_d_parsed"].min().strftime("%Y-%m"),
        "issue_month_max": block["issue_d_parsed"].max().strftime("%Y-%m"),
        "deployed_metrics": score_metrics(y, served),
    }


def run_evaluation(artifact_dir: str | Path, *, config_path: str | Path, out_dir: str | Path,
                   confirm_frozen: bool, rerun_reason: str | None = None,
                   ledger_dir: str | Path | None = None) -> dict:
    """Guards, then both blocks. Returns the contents of test_evaluation.json.

    `ledger_dir` holds the attempt ledger (default `DEFAULT_LEDGER_DIR`). It is a parameter for
    tests only, not a CLI argument.
    """
    if not confirm_frozen:
        raise PipelineError("refusing to read the test blocks without --confirm-frozen")
    config_path, out_dir, artifact_dir = Path(config_path), Path(out_dir), Path(artifact_dir)
    config = load_config(config_path)
    frozen = load_frozen(artifact_dir, config)
    ledger_dir = Path(DEFAULT_LEDGER_DIR if ledger_dir is None else ledger_dir)
    prior = _check_rerun(out_dir, ledger_dir, rerun_reason)
    _log_attempt(ledger_dir, frozen.artifact["metadata"]["version"], rerun_reason)
    if prior:
        out_dir = out_dir / f"attempt_{prior + 1}"

    raw = load_accepted_loans(config, downcast=True)
    pops = prepare_populations(raw, config, include_test=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    blocks = {"primary": pops.test, "secondary": pops.secondary}
    results = {}
    for name, block in blocks.items():
        if block is None or block["target"].nunique() < 2:
            raise PipelineError(f"the {name} test block is empty or has one class")
        results[name] = evaluate_block(name, block, frozen, config, out_dir)
        logger.info("scored %s block: %d rows", name, results[name]["rows"])

    summary = {
        "version": frozen.artifact["metadata"]["version"],
        "artifact_sha256": frozen.manifest["files"][ARTIFACT_NAME],
        **git_state(),
        "config_sha256": config_sha256(config_path),
        "raw_data_sha256": raw_data_sha256(config),
        "evaluated_utc": utc_now(),
        "rerun_reason": rerun_reason,
        "blocks": results,
        "notes": [SECONDARY_NOTE],
    }
    (out_dir / EVALUATION_FILE).write_text(json.dumps(clean_json(summary), indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--artifact", required=True, help="models/<version>")
    parser.add_argument("--confirm-frozen", action="store_true",
                        help="the owner has frozen the model; the test blocks are scored once")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "config" / "config.yaml"))
    parser.add_argument("--out", default="reports/metrics/m2/test")
    parser.add_argument("--rerun-reason", default=None)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        summary = run_evaluation(args.artifact, config_path=args.config, out_dir=args.out,
                                 confirm_frozen=args.confirm_frozen, rerun_reason=args.rerun_reason)
    except PipelineError as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    for name, res in summary["blocks"].items():
        m = res["deployed_metrics"]
        print(f"{name}: {res['rows']} loans, default rate {res['default_rate']:.4f}, "
              f"AUC {m['roc_auc']:.4f}, Brier {m['brier']:.4f}, slope {m['calibration_slope']:.3f}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
