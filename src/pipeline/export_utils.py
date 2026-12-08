"""Helpers shared by the final export and the test evaluation.

Provenance (git state, config and data hashes), NaN-free JSON, and the record-by-record
scoring path that mirrors what the API does with an `ArtifactScorer`.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.load_data import PROJECT_ROOT
from src.pipeline.prepare import file_sha256
from src.serving.scorer import ArtifactScorer

# Config sections that define the train and validation populations. The selection stage
# keys its population cache on them.
KEY_SECTIONS = ("performance_window", "split", "target", "application_model")
# Sections that decide which rows and labels each population holds: KEY_SECTIONS plus the
# secondary test block (its dates and maturity buffer). `evaluation` only sets bootstrap
# sizes and seeds, so it does not change any population.
POPULATION_SECTIONS = (*KEY_SECTIONS, "secondary_test")
UNKNOWN = "unknown"
GIT_TIMEOUT_SECONDS = 30


class PipelineError(RuntimeError):
    """A refusal or a failed check in the finalize and test-evaluation CLIs."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _git(*args: str) -> str | None:
    try:
        done = subprocess.run(
            ["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True,
            timeout=GIT_TIMEOUT_SECONDS, check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip()


def git_state() -> dict:
    """Current commit SHA and whether the working tree has uncommitted changes."""
    sha = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain")
    return {
        "git_sha": sha or UNKNOWN,
        "git_dirty": None if status is None else bool(status),
    }


def sections_sha256(config: dict, names: tuple[str, ...]) -> str:
    """SHA-256 of the canonical JSON of the named config sections.

    Unlike the whole-file hash, comment and unrelated edits do not change it.
    """
    sections = {name: config[name] for name in names}
    text = json.dumps(sections, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def population_config_sha256(config: dict) -> str:
    return sections_sha256(config, POPULATION_SECTIONS)


def raw_data_sha256(config: dict) -> str:
    return file_sha256(PROJECT_ROOT / config["paths"]["raw_data"])


def clean_json(obj):
    """Convert numpy and pandas scalars to Python types and NaN or infinity to None."""
    if isinstance(obj, dict):
        return {str(k): clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray)):
        return [clean_json(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        value = float(obj)
        return value if math.isfinite(value) else None
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    if obj is pd.NA or obj is pd.NaT:
        return None
    return obj


def _plain(value):
    """A record value as a plain Python object, with every missing marker as None."""
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or pd.isna(value):
        return None
    return value


def frame_to_records(df: pd.DataFrame, columns: list[str]) -> list[dict]:
    """Rows of `df[columns]` as dicts of Python scalars, the way an API request arrives."""
    return [
        {c: _plain(v) for c, v in zip(columns, row)}
        for row in df[columns].itertuples(index=False, name=None)
    ]


def score_with_artifact(scorer: ArtifactScorer, df: pd.DataFrame, raw_inputs: list[str]) -> np.ndarray:
    """Calibrated PD per row from the serving path, one record at a time."""
    return np.array([scorer.predict_pd(r) for r in frame_to_records(df, raw_inputs)], dtype=float)
