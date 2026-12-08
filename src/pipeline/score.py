"""Batch scoring with the application-time model, plus the legacy benchmark path.

The application-time model (`final_model.version` in config.yaml, `pd-app-v1`) is scored
from its JSON artifact with `ArtifactScorer`, the same code the serving path uses. The
artifact's SHA-256 is checked against its manifest and no pickle is read.

`load_legacy_artifacts` and `score_legacy_batch` score the origination-time benchmark
(`models/lr_model_v1.pkl`, 27 WOE inputs including grade, sub_grade and int_rate). Only
Notebooks 11 and 12 use them.

Risk tier boundaries are a hypothetical illustrative policy (there's no real production
threshold to draw on here, same caveat as the fairness audit's approval threshold). They
live in config.yaml under `scoring`, as fixed bands, not fit to whatever population is
being scored, so tiers stay comparable across scoring runs over time.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.explainability.shap_reason_codes import label_for
from src.features.application_features import DATE_FORMAT, derive_application_features
from src.features.woe_binning import load_woe_map, transform
from src.models.train_logistic import load_model
from src.pipeline.export_utils import frame_to_records
from src.serving.scorer import ArtifactScorer

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Raw columns behind each derived input (src/features/application_features.py).
DERIVED_SOURCES = {
    "fico_score": ["fico_range_low", "fico_range_high"],
    "credit_history_months": ["earliest_cr_line", "issue_d"],
}
DATE_COLUMNS = ("earliest_cr_line", "issue_d")
FICO_RANGE = (300.0, 850.0)
N_REASONS = 3
EXAMPLE_ROWS = 3


class InputError(ValueError):
    """An input file the scorer cannot use as given. The message says what to fix."""


def load_application_scorer(config: dict) -> ArtifactScorer:
    """The deployed model's scorer, after the manifest SHA-256 check."""
    version = config["final_model"]["version"]
    path = PROJECT_ROOT / config["paths"]["models_dir"] / version
    if not (path / "artifact.json").is_file():
        raise InputError(
            f"model artifact not found at {path}. Build it with the M2 commands in README.md "
            "(python -m src.pipeline.finalize)."
        )
    return ArtifactScorer.from_dir(path)


def _model_inputs(scorer: ArtifactScorer) -> list[str]:
    return [f["name"] for f in scorer.features]


def required_columns(scorer: ArtifactScorer) -> list[str]:
    """Raw CSV columns the model needs, with each derived input replaced by its sources."""
    columns: list[str] = []
    for name in _model_inputs(scorer):
        for col in DERIVED_SOURCES.get(name, [name]):
            if col not in columns:
                columns.append(col)
    return columns


def _numeric_raw_columns(scorer: ArtifactScorer) -> list[str]:
    numeric = [f["name"] for f in scorer.features if f["type"] == "numeric"]
    columns: list[str] = []
    for name in numeric:
        columns += [c for c in DERIVED_SOURCES.get(name, [name]) if c not in DATE_COLUMNS]
    return columns


def _rows(mask: pd.Series) -> str:
    """Count and first data-row numbers (1 = first row after the header) where mask is true."""
    positions = np.flatnonzero(mask.to_numpy()) + 1
    shown = ", ".join(str(p) for p in positions[:EXAMPLE_ROWS])
    return f"{len(positions)} row(s), e.g. data row {shown}"


def _check_numeric(df: pd.DataFrame, columns: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """Coerce numeric columns. Returns the coerced frame and one problem per bad column."""
    out = df.copy()
    problems = []
    for col in columns:
        values = pd.to_numeric(df[col], errors="coerce")
        not_numeric = df[col].notna() & values.isna()
        if not_numeric.any():
            problems.append(f"{col}: non-numeric values in {_rows(not_numeric)}")
        infinite = values.isin([math.inf, -math.inf])
        if infinite.any():
            problems.append(f"{col}: infinite values in {_rows(infinite)}")
        out[col] = values
    return out, problems


def _check_ranges(df: pd.DataFrame, columns: list[str]) -> list[str]:
    """Values no applicant can have. Unusual but possible values are not rejected here."""
    problems = []
    for col in columns:
        values = df[col]
        if col.startswith("fico_range"):
            bad = values.notna() & ~values.between(*FICO_RANGE)
            rule = f"outside the FICO range {FICO_RANGE[0]:.0f} to {FICO_RANGE[1]:.0f}"
        elif col == "loan_amnt":
            bad = values.notna() & (values <= 0)
            rule = "zero or negative"
        else:
            bad = values.notna() & (values < 0)
            rule = "negative"
        if bad.any():
            problems.append(f"{col}: {rule} in {_rows(bad)}")
    return problems


def _check_dates(df: pd.DataFrame) -> list[str]:
    problems = []
    for col in DATE_COLUMNS:
        if col not in df:
            continue
        parsed = pd.to_datetime(df[col], format=DATE_FORMAT, errors="coerce")
        bad = df[col].notna() & parsed.isna()
        if bad.any():
            problems.append(f"{col}: dates not in Mon-YYYY form (e.g. Sep-1989) in {_rows(bad)}")
    return problems


def _warnings(df: pd.DataFrame, scorer: ArtifactScorer) -> list[str]:
    """Valid inputs the model has not seen: scored, but worth knowing about."""
    schema = scorer.artifact["metadata"].get("input_schema", {})
    notes = []
    for name, spec in schema.items():
        values = df[name].dropna()
        if spec["type"] == "categorical":
            unseen = values[~values.astype(str).isin(spec["categories"])]
            if len(unseen):
                examples = ", ".join(repr(v) for v in unseen.astype(str).unique()[:EXAMPLE_ROWS])
                notes.append(f"{name}: {len(unseen)} value(s) not seen in training ({examples}); "
                             "scored with the model's catch-all bin")
        elif spec.get("min") is not None:
            outside = values[(values < spec["min"]) | (values > spec["max"])]
            if len(outside):
                notes.append(f"{name}: {len(outside)} value(s) outside the training range "
                             f"{spec['min']:g} to {spec['max']:g}; scored with the end bins")
    return notes


def validate_application_input(df: pd.DataFrame, scorer: ArtifactScorer) -> tuple[pd.DataFrame, list[str]]:
    """Check a raw loan frame and return (frame with model inputs added, warnings).

    Raises InputError for an empty frame, missing columns, non-numeric or infinite
    numbers, impossible values and unparseable dates. Missing values are allowed: the
    model has a bin for them. Unseen categories and values outside the training range
    are scored and reported as warnings.
    """
    if df.empty:
        raise InputError("the input has no rows")
    missing = [c for c in required_columns(scorer) if c not in df.columns]
    if missing:
        raise InputError(f"the input is missing required columns: {', '.join(missing)}")
    checked, problems = _check_numeric(df, _numeric_raw_columns(scorer))
    problems += _check_ranges(checked, _numeric_raw_columns(scorer))
    problems += _check_dates(checked)
    if problems:
        raise InputError("invalid input values:\n  " + "\n  ".join(problems))
    derived = derive_application_features(checked)
    return derived, _warnings(derived, scorer)


def assign_risk_tier(predicted_pd: pd.Series, config: dict) -> pd.Series:
    cfg = config["scoring"]
    return pd.cut(predicted_pd, bins=cfg["risk_tier_boundaries"], labels=cfg["risk_tier_labels"], include_lowest=True)


def _reasons(scorer: ArtifactScorer, record: dict) -> list[str]:
    """Labels of the inputs that raised this applicant's log-odds most above the reference."""
    return [label_for(c["feature"]) for c in scorer.contributions(record) if c["contribution"] > 0][:N_REASONS]


def score_application_batch(df_raw: pd.DataFrame, scorer: ArtifactScorer, config: dict,
                            with_reasons: bool = True) -> tuple[pd.DataFrame, list[str]]:
    """Validate and score raw loan rows with the application-time model.

    Returns (scores, warnings). Scores have one row per input row, in input order:
    predicted_pd, risk_tier and, if `with_reasons`, reason_1 to reason_3 (empty when fewer
    inputs raised the estimate).
    """
    df, warnings = validate_application_input(df_raw, scorer)
    records = frame_to_records(df, _model_inputs(scorer))
    out = pd.DataFrame(index=df_raw.index)
    out["predicted_pd"] = [scorer.predict_pd(r) for r in records]
    out["risk_tier"] = assign_risk_tier(out["predicted_pd"], config).astype(str)
    if with_reasons:
        reasons = [_reasons(scorer, r) for r in records]
        for i in range(N_REASONS):
            out[f"reason_{i + 1}"] = [r[i] if i < len(r) else "" for r in reasons]
    return out, warnings


def load_legacy_artifacts(config: dict) -> tuple[dict, dict]:
    """The origination-time benchmark LR and its WOE map (pickles written by Notebooks 5 and 6)."""
    models_dir = PROJECT_ROOT / config["paths"]["models_dir"]
    lr_result = load_model(models_dir / "lr_model_v1.pkl")
    woe_map = load_woe_map(models_dir / "woe_map_v1.pkl")
    return lr_result, woe_map


def score_legacy_batch(df_raw: pd.DataFrame, lr_result: dict, woe_map: dict, config: dict) -> pd.DataFrame:
    """Score raw loan rows with the origination-time benchmark: apply the fitted WOE
    transform, predict PD with the LR model, and assign a risk tier. One row per input row."""
    df_woe = transform(df_raw, woe_map)
    predicted_pd = lr_result["model"].predict_proba(df_woe[lr_result["feature_columns"]])[:, 1]

    out = pd.DataFrame(index=df_raw.index)
    out["predicted_pd"] = predicted_pd
    out["risk_tier"] = assign_risk_tier(out["predicted_pd"], config).astype(str)
    return out
