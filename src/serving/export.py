"""Export a fitted WOE map and logistic regression to a JSON artifact with a manifest.

The artifact is everything `src.serving.scorer.ArtifactScorer` needs; no pickle is read
at serving time (ADR-004). `verify_manifest` lives in the scorer module (standard library
only) so the API image can check hashes without this module, and is re-exported here.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.features.woe_binning import OTHER_BIN
from src.serving.scorer import (
    ARTIFACT_NAME, CALIBRATION_METHODS, MANIFEST_NAME, SCHEMA_VERSION, sha256_file, verify_manifest,
)

__all__ = ["export_lr_artifact", "write_artifact", "verify_manifest"]

WOE_SUFFIX = "_woe"


def _edge_to_json(edge: float):
    if np.isneginf(edge):
        return "-inf"
    if np.isposinf(edge):
        return "inf"
    return float(edge)


def _numeric_spec(info: dict) -> dict:
    edges = [_edge_to_json(e) for e in np.asarray(info["edges"], dtype=float)]
    n_bins = len(edges) - 1
    bin_woe = {int(k): float(v) for k, v in info["bin_woe"].items()}
    # woe_binning.transform fills a bin that has no training rows with missing_woe.
    return {
        "type": "numeric",
        "edges": edges,
        "bin_woe": [bin_woe.get(i, float(info["missing_woe"])) for i in range(n_bins)],
        "missing_woe": float(info["missing_woe"]),
    }


def _categorical_spec(info: dict) -> dict:
    return {
        "type": "categorical",
        "category_to_bin": {str(k): str(v) for k, v in info["category_to_bin"].items()},
        "bin_woe": {str(k): float(v) for k, v in info["bin_woe"].items()},
        "missing_woe": float(info["missing_woe"]),
        "other_woe": float(info["other_woe"]),
        "other_bin": OTHER_BIN,
    }


def _check_calibration(calibration: dict) -> dict:
    method = calibration.get("method")
    if method not in CALIBRATION_METHODS:
        raise ValueError(f"unknown calibration method {method!r}")
    return {k: (v if isinstance(v, str) else float(v)) for k, v in calibration.items()}


def export_lr_artifact(
    woe_map: dict, model, feature_columns: list[str], *,
    reference_woe: dict, calibration: dict, metadata: dict,
) -> dict:
    """Build the JSON-serializable artifact.

    `feature_columns` are the model input names in coefficient order (`<column>_woe`).
    `reference_woe` maps each of those names to the training-mean WOE.
    """
    coef = np.asarray(model.coef_, dtype=float).ravel()
    if len(coef) != len(feature_columns):
        raise ValueError("feature_columns and model coefficients differ in length")
    features = []
    for name, c in zip(feature_columns, coef):
        if not name.endswith(WOE_SUFFIX):
            raise ValueError(f"feature column {name!r} does not end with {WOE_SUFFIX!r}")
        raw = name[: -len(WOE_SUFFIX)]
        if raw in woe_map["numeric"]:
            spec = _numeric_spec(woe_map["numeric"][raw])
        elif raw in woe_map["categorical"]:
            spec = _categorical_spec(woe_map["categorical"][raw])
        else:
            raise KeyError(f"{raw!r} is not in the WOE map")
        if name not in reference_woe:
            raise KeyError(f"no reference WOE for {name!r}")
        features.append({
            "name": raw, "column": name, **spec,
            "coefficient": float(c), "reference_woe": float(reference_woe[name]),
        })
    return {
        "schema_version": SCHEMA_VERSION,
        "features": features,
        "intercept": float(np.ravel(model.intercept_)[0]),
        "calibration": _check_calibration(calibration),
        "metadata": metadata,
    }


def write_artifact(artifact: dict, out_dir: str | Path, *, metadata: dict) -> dict:
    """Write artifact.json and manifest.json (SHA-256, UTC timestamp, metadata). Returns the manifest."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = out_dir / ARTIFACT_NAME
    artifact_path.write_text(
        json.dumps(artifact, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8"
    )
    manifest = {
        "files": {ARTIFACT_NAME: sha256_file(artifact_path)},
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "metadata": metadata,
    }
    (out_dir / MANIFEST_NAME).write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8"
    )
    return manifest
