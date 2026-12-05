"""Application-time feature definition (ADR-009).

The deployed model sees only what an applicant supplies before underwriting. This
module derives two features from raw columns, resolves the exclusion lists in
`application_model` of the config, and builds the named feature sets. The dtype map
from `application_dtype_map` is the fixed serving schema (ENG-10).
"""

from __future__ import annotations

import pandas as pd

from src.data.leakage_audit import months_between

DATE_FORMAT = "%b-%Y"
DERIVED_NUMERIC = ("fico_score", "credit_history_months")


def derive_application_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a new frame with fico_score and credit_history_months added.

    fico_score is the mean of fico_range_low and fico_range_high.
    credit_history_months is whole months from earliest_cr_line to issue_d (both
    "%b-%Y", e.g. "Sep-1989"), and NaN when either date is missing or unparseable.
    The input frame is not changed.
    """
    out = df.copy()
    out["fico_score"] = (df["fico_range_low"] + df["fico_range_high"]) / 2
    earliest = pd.to_datetime(df["earliest_cr_line"], format=DATE_FORMAT, errors="coerce")
    issued = pd.to_datetime(df["issue_d"], format=DATE_FORMAT, errors="coerce")
    out["credit_history_months"] = months_between(issued, earliest).astype(float)
    return out


def _application_config(config: dict) -> dict:
    return config["application_model"]


def excluded_columns(config: dict) -> set[str]:
    """Every column the application-time model must not use.

    Union of the underwriting outputs, untrainable columns and policy exclusions in
    `application_model`, plus the project-wide leakage and excluded-feature lists.
    """
    app = _application_config(config)
    excluded = {item["column"] for item in app["excluded_underwriting_outputs"]}
    excluded |= set(app["excluded_untrainable"])
    excluded |= {item["column"] for item in app["excluded_policy"]}
    excluded |= set(config.get("leakage_columns", []))
    excluded |= {item["column"] for item in config.get("excluded_features", [])}
    return excluded


def allowed_columns(df: pd.DataFrame, config: dict, dtype_map: dict[str, str]) -> list[str]:
    """Candidate columns of `df` that survive every exclusion, plus the derived features present."""
    excluded = excluded_columns(config)
    allowed = [c for c in df.columns if c in dtype_map and c not in excluded]
    derived = [c for c in DERIVED_NUMERIC if c in df.columns and c not in allowed]
    return allowed + derived


def feature_set(name: str, df: pd.DataFrame, config: dict, dtype_map: dict[str, str]) -> list[str]:
    """Resolve a named feature set (compact, compact_no_home or full) to column names.

    Raises ValueError for an unknown name, or when a listed column is not allowed
    or not present in `df`.
    """
    sets = _application_config(config)["feature_sets"]
    if name not in sets:
        raise ValueError(f"unknown feature set {name!r}; choose from {sorted(sets)}")
    allowed = allowed_columns(df, config, dtype_map)
    if sets[name] == "all_allowed":
        return allowed
    missing = [c for c in sets[name] if c not in allowed]
    if missing:
        raise ValueError(f"feature set {name!r} has columns that are not allowed or not present: {missing}")
    return list(sets[name])


def assert_no_excluded(columns: list[str], config: dict) -> None:
    """Raise ValueError naming any column in `columns` that is excluded."""
    bad = sorted(set(columns) & excluded_columns(config))
    if bad:
        raise ValueError(f"excluded columns in the feature list: {bad}")


def application_dtype_map(dtype_map: dict[str, str], config: dict) -> dict[str, str]:
    """Fixed serving schema: derived features added as numeric, excluded columns removed."""
    excluded = excluded_columns(config)
    schema = {c: t for c, t in dtype_map.items() if c not in excluded}
    for col in DERIVED_NUMERIC:
        schema[col] = "numeric"
    return schema
