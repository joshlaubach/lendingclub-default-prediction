"""M2 model selection on the 2015 validation split.

Run with `python -m src.pipeline.select [run] [--config ...] [--out reports/metrics/m2]`.
The rules (window choice, C, calibration choice, GBM grid, benchmarks) are pre-registered
in config/config.yaml under `model_selection` and are implemented here as written.

The test blocks are never built or scored here: populations are prepared with the test
blocks switched off, so a selection run cannot read them.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import logging
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.leakage_audit import drop_unparseable_rows, restrict_training_window
from src.data.load_data import PROJECT_ROOT, load_accepted_loans, load_config
from src.data.reject_compare import compare_populations, summarize_accepted, summarize_rejected
from src.features.application_features import assert_no_excluded, derive_application_features
from src.features.woe_binning import load_woe_map, transform
from src.models.benchmarks import DEFAULT_C, fit_benchmark
from src.models.incremental import paired_auc_difference
from src.models.metrics import score_metrics
from src.models.train_gbm import prepare_features, train_gbm
from src.models.train_logistic import load_model
from src.pipeline.candidates import PRICING_AWARE, candidate_columns, fit_woe_lr, iv_threshold_for, score_logit
from src.pipeline.prepare import Populations, file_sha256, prepare_populations
from src.pipeline.select_reports import (
    calibration_choice,
    fairness_tables,
    incremental_value,
    psi_table,
    validation_halves,
)

logger = logging.getLogger(__name__)

DEPLOYABLE = ("compact", "compact_no_home", "full")
FAIRNESS_CANDIDATES = ("compact", "compact_no_home")
BASELINE_MODEL = "compact"
DEFAULT_CONFIG = "config/config.yaml"
DEFAULT_OUT = "reports/metrics/m2"
CACHE_SUBDIR = "m2"
CACHE_FILE = "populations.pkl"
CACHE_KEY_FILE = "populations.key.json"
KEY_SECTIONS = ("performance_window", "split", "target", "application_model")
LEGACY_MODEL = "lr_model_v1.pkl"
LEGACY_WOE = "woe_map_v1.pkl"
GBM_NOTE = "LightGBM uses validation for early stopping and setting choice, so its validation AUC is slightly optimistic."
RUN_RECORD = "selection_run.json"


# ---------------------------------------------------------------------------
# Pure selection rules


def choose_window(diff: dict, earlier: str, later: str) -> tuple[str, str]:
    """The higher-AUC window wins only if the interval of the difference excludes zero.

    `diff` is paired_auc_difference(y, later_pred, earlier_pred), so a positive difference
    favours the later window. Otherwise the later window is taken (config comment).
    """
    low, high = float(diff["ci_low"]), float(diff["ci_high"])
    level = f"{diff['confidence']:.0%}"
    interval = f"difference {diff['difference']:+.5f}, {level} interval [{low:+.5f}, {high:+.5f}]"
    if low > 0:
        return later, f"later window has the higher AUC and the interval excludes zero ({interval})"
    if high < 0:
        return earlier, f"earlier window has the higher AUC and the interval excludes zero ({interval})"
    return later, f"interval includes zero, so the later window is taken ({interval})"


# ---------------------------------------------------------------------------
# Populations and cache


def raw_data_path(config: dict) -> Path:
    return PROJECT_ROOT / config["paths"]["raw_data"]


def config_sections_sha256(config: dict) -> str:
    """SHA-256 of the canonical JSON of the config sections that define the populations."""
    sections = {name: config[name] for name in KEY_SECTIONS}
    text = json.dumps(sections, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def cache_key(config: dict) -> dict:
    stat = raw_data_path(config).stat()
    return {"raw_size": stat.st_size, "raw_mtime_ns": stat.st_mtime_ns, "config_sha256": config_sections_sha256(config)}


def load_or_build_populations(config: dict, cache_dir: Path, use_cache: bool) -> tuple[Populations, bool]:
    """Reuse the pickled populations when the cache key matches; otherwise rebuild and store."""
    pkl, key_path = cache_dir / CACHE_FILE, cache_dir / CACHE_KEY_FILE
    key = cache_key(config)
    if use_cache and pkl.exists() and key_path.exists():
        if json.loads(key_path.read_text(encoding="utf-8")) == key:
            logger.info("reusing cached populations from %s", pkl)
            return pd.read_pickle(pkl), True
    raw = load_accepted_loans(config, downcast=True)
    pops = prepare_populations(raw, config, include_test=False)
    cache_dir.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(pops, pkl)
    key_path.write_text(json.dumps(key), encoding="utf-8")
    return pops, False


def population_counts_table(pops: Populations) -> pd.DataFrame:
    rows = [{"name": k, "value": v} for k, v in {**pops.counts, **pops.split_rows}.items()]
    rows.append({"name": "train_default_rate", "value": float(pops.train["target"].mean())})
    rows.append({"name": "validation_default_rate", "value": float(pops.val["target"].mean())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Training window


def compare_windows(pops: Populations, config: dict) -> dict:
    """Fit the rule's feature set on each window and compare validation AUCs (paired bootstrap)."""
    sel = config["model_selection"]
    starts = sorted(config["application_model"]["training_window_starts"])
    if len(starts) != 2:
        raise ValueError("the window rule compares exactly two training window starts")
    name = sel["window_rule_feature_set"]
    fits, rows = {}, []
    for start in starts:
        window = restrict_training_window(pops.train, start)
        cols = candidate_columns(name, window, config, pops.dtype_map)
        fits[start] = fit_woe_lr(window, pops.val, cols, pops.dtype_map, config, iv_threshold=iv_threshold_for(name, config))
        rows.append({
            "window_start": start, "train_rows": len(window), "train_default_rate": float(window["target"].mean()),
            "C": fits[start]["C"], **{f"val_{k}": v for k, v in score_metrics(pops.val["target"], fits[start]["val_pred"]).items()},
        })
        logger.info("window %s: %d training rows, validation AUC %.4f", start, len(window), rows[-1]["val_roc_auc"])
    earlier, later = starts
    diff = paired_auc_difference(
        pops.val["target"].to_numpy(), fits[later]["val_pred"], fits[earlier]["val_pred"],
        sel["n_bootstrap"], sel["seed"], sel["confidence"],
    )
    chosen, reason = choose_window(diff, earlier, later)
    table = pd.DataFrame(rows).assign(
        auc_difference_later_minus_earlier=diff["difference"], ci_low=diff["ci_low"], ci_high=diff["ci_high"],
        confidence=diff["confidence"], reason=reason,
    )
    table["chosen"] = table["window_start"] == chosen
    return {"fits": fits, "table": table, "chosen": chosen, "reason": reason}


# ---------------------------------------------------------------------------
# Candidates


def fit_lr_candidates(train: pd.DataFrame, pops: Populations, config: dict, reuse: dict[str, dict]) -> dict[str, dict]:
    """Deployable LRs and the pricing-aware benchmark on the chosen window."""
    fitted = {}
    for name in (*DEPLOYABLE, PRICING_AWARE):
        if name in reuse:
            fitted[name] = reuse[name]
            continue
        cols = candidate_columns(name, train, config, pops.dtype_map)
        fitted[name] = fit_woe_lr(train, pops.val, cols, pops.dtype_map, config, iv_threshold=iv_threshold_for(name, config))
        logger.info("fitted %s: C=%g, %d model columns", name, fitted[name]["C"], len(fitted[name]["feature_columns"]))
    return fitted


def fit_benchmarks(train: pd.DataFrame, pops: Populations, config: dict) -> dict[str, dict]:
    """Benchmarks from `model_selection.benchmarks`. C is the module default (1.0), not tuned."""
    seed = config["model_selection"]["seed"]
    return {
        name: fit_benchmark(train, pops.val, list(cols), config["woe"], c=DEFAULT_C, seed=seed, dtype_map=pops.dtype_map)
        for name, cols in config["model_selection"]["benchmarks"].items()
    }


def gbm_settings_list(config: dict) -> list[dict]:
    grid = config["model_selection"]["gbm_grid"]
    keys = list(grid)
    return [dict(zip(keys, values)) for values in itertools.product(*(grid[k] for k in keys))]


def fit_gbm_candidate(train: pd.DataFrame, pops: Populations, config: dict, columns: list[str]) -> dict:
    """Application-time LightGBM on the full candidate's columns, over the reduced grid."""
    result = train_gbm(train, pops.val, pops.dtype_map, keep=columns, settings_list=gbm_settings_list(config))
    x_val = prepare_features(pops.val, result["numeric_cols"], result["categorical_cols"])
    result["val_pred"] = result["model"].predict_proba(x_val)[:, 1]
    return result


def score_legacy(val: pd.DataFrame, config: dict) -> tuple[np.ndarray, int] | None:
    """Validation PDs and input count of the origination-time LR (models/lr_model_v1.pkl).

    Returns None, with a logged warning, when either artifact file is missing."""
    models_dir = PROJECT_ROOT / config["paths"]["models_dir"]
    model_path, woe_path = models_dir / LEGACY_MODEL, models_dir / LEGACY_WOE
    if not (model_path.exists() and woe_path.exists()):
        logger.warning("legacy reference skipped: %s or %s not found", model_path, woe_path)
        return None
    result, woe_map = load_model(model_path), load_woe_map(woe_path)
    x_val = transform(val, woe_map)
    cols = result["feature_columns"]
    return result["model"].predict_proba(x_val[cols])[:, 1], len(cols)


def model_entries(lr: dict, bench: dict, gbm: dict | None, legacy: tuple[np.ndarray, int] | None) -> dict[str, dict]:
    """One entry per scored model: kind, validation PDs, input count and C or settings."""
    entries = {}
    for name, fit in lr.items():
        kind = "benchmark" if name == PRICING_AWARE else "deployable"
        entries[name] = {"kind": kind, "pred": fit["val_pred"], "n_inputs": len(fit["feature_columns"]), "C": fit["C"]}
    for name, fit in bench.items():
        entries[name] = {"kind": "benchmark", "pred": fit["val_pred"], "n_inputs": len(fit["feature_columns"]), "C": DEFAULT_C}
    if gbm is not None:
        entries["lightgbm_full"] = {
            "kind": "benchmark", "pred": gbm["val_pred"], "settings": json.dumps(gbm["hyperparams"], sort_keys=True),
            "n_inputs": len(gbm["numeric_cols"]) + len(gbm["categorical_cols"]), "note": GBM_NOTE,
        }
    if legacy is not None:
        entries["legacy_origination_lr"] = {"kind": "reference", "pred": legacy[0], "n_inputs": legacy[1]}
    return entries


def candidates_table(entries: dict[str, dict], y_val) -> pd.DataFrame:
    rows = []
    for name, e in entries.items():
        base = {"name": name, "kind": e["kind"], "n_inputs": e["n_inputs"], "C": e.get("C"), "settings": e.get("settings", ""), "note": e.get("note", "")}
        rows.append({**base, **score_metrics(y_val, e["pred"])})
    return pd.DataFrame(rows)


def auc_differences_table(entries: dict[str, dict], y_val, config: dict) -> pd.DataFrame:
    """Paired bootstrap of each model's validation AUC minus the compact LR's."""
    sel = config["model_selection"]
    y = np.asarray(y_val)
    rows = []
    for name, e in entries.items():
        if name == BASELINE_MODEL:
            continue
        d = paired_auc_difference(y, e["pred"], entries[BASELINE_MODEL]["pred"], sel["n_bootstrap"], sel["seed"], sel["confidence"])
        rows.append({"model": name, "baseline": BASELINE_MODEL, **d})
    return pd.DataFrame(rows)


def coefficients_table(fits: dict[str, dict]) -> pd.DataFrame:
    """Coefficients per model column. WOE is ln(good/bad), so a positive coefficient is a wrong sign."""
    rows = [
        {"candidate": name, "model_column": col, "coefficient": float(coef), "positive_coefficient": bool(coef > 0)}
        for name, fit in fits.items()
        for col, coef in zip(fit["feature_columns"], fit["model"].coef_[0])
    ]
    return pd.DataFrame(rows)


def lr_grids_table(lr: dict[str, dict]) -> pd.DataFrame:
    return pd.concat([fit["grid"].assign(candidate=name) for name, fit in lr.items()], ignore_index=True)


# ---------------------------------------------------------------------------
# Output and run record


class OutputWriter:
    """Writes CSVs into one folder and remembers their names for the run record."""

    def __init__(self, out_dir: Path):
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.files: list[str] = []

    def csv(self, df: pd.DataFrame, name: str) -> None:
        df.to_csv(self.out_dir / name, index=False)
        self.files.append(name)


def json_safe(value):
    """Python-native values with NaN and infinity as None, so json.dump(allow_nan=False) works."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    return value


def git_state() -> dict:
    """HEAD SHA and whether the working tree has uncommitted changes (None if git fails)."""
    def _git(*args: str) -> str | None:
        try:
            out = subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True)
        except (OSError, subprocess.CalledProcessError):
            logger.warning("git %s failed", " ".join(args))
            return None
        return out.stdout.strip()
    status = _git("status", "--porcelain")
    return {"git_sha": _git("rev-parse", "HEAD"), "git_dirty": None if status is None else bool(status)}


def write_run_record(writer: OutputWriter, record: dict) -> None:
    writer.files.append(RUN_RECORD)
    record = {**record, "output_files": sorted(writer.files)}
    text = json.dumps(json_safe(record), indent=2, allow_nan=False)
    (writer.out_dir / RUN_RECORD).write_text(text + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Run


def _score_pairs(lr: dict[str, dict], train: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Uncalibrated PDs on the training window and on validation, for each deployable LR."""
    return {
        name: (1.0 / (1.0 + np.exp(-score_logit(lr[name], train))), lr[name]["val_pred"]) for name in DEPLOYABLE
    }


def run_reports(lr: dict[str, dict], train: pd.DataFrame, pops: Populations, config: dict, writer: OutputWriter) -> dict:
    """Calibration choice, incremental value, fairness and PSI. Returns the chosen calibrations."""
    val, y_val = pops.val, pops.val["target"].to_numpy()
    fit_mask, eval_mask = validation_halves(val, config)
    choices, cal_rows, deciles, incr = {}, [], [], []
    for name in DEPLOYABLE:
        logit = lr[name]["val_logit"]
        cal = calibration_choice(name, y_val[fit_mask], logit[fit_mask], y_val[eval_mask], logit[eval_mask], config)
        choices[name] = {"method": cal["method"], "reason": cal["reason"]}
        cal_rows.append(cal["rows"])
        deciles.append(cal["deciles"])
        incr.append(incremental_value(name, val, logit, fit_mask, eval_mask, config))
    writer.csv(pd.concat(cal_rows, ignore_index=True), "calibration_choice.csv")
    writer.csv(pd.concat(deciles, ignore_index=True), "calibration_deciles.csv")
    writer.csv(pd.DataFrame(incr), "incremental_value.csv")

    fair, aucs = zip(*(fairness_tables(n, val, lr[n]["val_pred"], config) for n in FAIRNESS_CANDIDATES))
    writer.csv(pd.concat(fair, ignore_index=True), "fairness.csv")
    writer.csv(pd.concat(aucs, ignore_index=True), "subgroup_auc.csv")

    numeric_inputs = [c for c in lr["compact"]["columns"] if pops.dtype_map.get(c) == "numeric"]
    writer.csv(psi_table(_score_pairs(lr, train), train, val, numeric_inputs, config), "psi_validation.csv")
    return choices


def write_model_tables(entries: dict, lr: dict, bench: dict, y_val, config: dict, writer: OutputWriter) -> None:
    writer.csv(candidates_table(entries, y_val), "candidates_validation.csv")
    writer.csv(lr_grids_table(lr), "lr_grids.csv")
    writer.csv(coefficients_table({**lr, **bench}), "coefficients.csv")
    writer.csv(lr["full"]["iv_summary"], "iv_full.csv")
    writer.csv(auc_differences_table(entries, y_val, config), "auc_differences.csv")


def run_selection(config_path: Path, out_dir: Path, cache_dir: Path | None = None, use_cache: bool = True, skip_gbm: bool = False) -> dict:
    """The full selection run. Returns the run record (also written as selection_run.json)."""
    started = datetime.now(timezone.utc)
    config = load_config(config_path)
    writer = OutputWriter(out_dir)
    cache_dir = cache_dir or PROJECT_ROOT / config["paths"]["interim_data"] / CACHE_SUBDIR
    pops, from_cache = load_or_build_populations(config, Path(cache_dir), use_cache)
    writer.csv(population_counts_table(pops), "population_counts.csv")

    window = compare_windows(pops, config)
    writer.csv(window["table"], "window_comparison.csv")
    train = restrict_training_window(pops.train, window["chosen"])
    rule_set = config["model_selection"]["window_rule_feature_set"]
    lr = fit_lr_candidates(train, pops, config, {rule_set: window["fits"][window["chosen"]]})
    for name in DEPLOYABLE:
        assert_no_excluded(lr[name]["columns"], config)
    bench = fit_benchmarks(train, pops, config)
    gbm = None if skip_gbm else fit_gbm_candidate(train, pops, config, lr["full"]["columns"])
    if gbm is not None:
        writer.csv(gbm["grid"], "gbm_grid.csv")
    entries = model_entries(lr, bench, gbm, score_legacy(pops.val, config))
    write_model_tables(entries, lr, bench, pops.val["target"], config, writer)
    choices = run_reports(lr, train, pops, config, writer)

    record = {
        "started_utc": started.isoformat(), "finished_utc": datetime.now(timezone.utc).isoformat(),
        **git_state(),
        "config_sha256": file_sha256(config_path), "raw_data_sha256": file_sha256(raw_data_path(config)),
        "populations_from_cache": from_cache,
        "counts": {**pops.counts, **pops.split_rows},
        "chosen_window": window["chosen"], "chosen_window_reason": window["reason"],
        "lr_c": {name: fit["C"] for name, fit in lr.items()},
        "calibration": choices,
        "gbm_settings": None if gbm is None else gbm["hyperparams"],
        "notes": [GBM_NOTE],
        "validation_auc": {name: float(score_metrics(pops.val["target"], e["pred"])["roc_auc"]) for name, e in entries.items()},
    }
    write_run_record(writer, record)
    return record


# ---------------------------------------------------------------------------
# reject-compare and CLI


def run_reject_compare(config_path: Path, out_dir: Path) -> Path:
    """Accepted vs rejected applicants by year (ADR-008), over all raw accepted rows."""
    config = load_config(config_path)
    raw = load_accepted_loans(config, downcast=True)
    kept, _ = drop_unparseable_rows(raw, config)
    accepted = summarize_accepted(derive_application_features(kept))
    rejected = summarize_rejected(PROJECT_ROOT / config["paths"]["raw_data_rejected"])
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "accepted_vs_rejected.csv"
    compare_populations(accepted, rejected).to_csv(path, index_label="year")
    return path


def summary_lines(record: dict) -> list[str]:
    lines = [f"chosen training window: {record['chosen_window']} ({record['chosen_window_reason']})"]
    lines += [f"  {name}: validation AUC {auc:.4f}" for name, auc in record["validation_auc"].items()]
    lines += [f"  calibration {name}: {c['method']}" for name, c in record["calibration"].items()]
    lines.append(f"note: {GBM_NOTE}")
    return lines


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m src.pipeline.select", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command")
    for name in ("run", "reject-compare"):
        p = sub.add_parser(name)
        p.add_argument("--config", default=DEFAULT_CONFIG)
        p.add_argument("--out", default=DEFAULT_OUT)
        if name == "run":
            p.add_argument("--no-cache", action="store_true", help="rebuild the populations instead of reusing the cache")
            p.add_argument("--skip-gbm", action="store_true", help="skip the LightGBM comparison")
            p.add_argument("--cache-dir", default=None, help="folder for the populations cache")
    return parser


def main(argv: list[str] | None = None) -> int:
    args_in = list(sys.argv[1:] if argv is None else argv)
    if not args_in or args_in[0] not in {"run", "reject-compare", "-h", "--help"}:
        args_in.insert(0, "run")
    args = build_parser().parse_args(args_in)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.command == "reject-compare":
        print(f"wrote {run_reject_compare(Path(args.config), Path(args.out))}")
        return 0
    cache_dir = Path(args.cache_dir) if args.cache_dir else None
    record = run_selection(Path(args.config), Path(args.out), cache_dir, not args.no_cache, args.skip_gbm)
    print("\n".join(summary_lines(record)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
