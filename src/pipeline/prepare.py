"""Labeled populations for M2 model selection and final evaluation.

One function builds every population from the raw accepted-loans frame, so the
selection stage, the final export and the test evaluation all start from the same rows:

1. Drop rows with no parseable issue date (the CSV's blank footer rows).
2. Add the derived application features (fico_score, credit_history_months).
3. Infer column types on the full frame (see woe_binning.infer_feature_dtypes).
4. Label with the 24-month window and the 6-month maturity buffer, count each
   population, and split the labeled loans by issue year.
5. Only when asked: the primary test block (January to June 2016) and the secondary
   block (July to December 2016, 0-month buffer, ADR-007).

The selection stage calls this with include_test=False. Rows from 2016 still pass through
parsing, labeling, counting, the time split (the test frame is discarded) and dtype
inference, but no 2016 label or feature statistic reaches any fit, and the test blocks
are not built or returned.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from src.data.leakage_audit import (
    add_performance_window_label,
    drop_unparseable_rows,
    label_secondary_block,
    population_counts,
    split_populations,
    time_split,
)
from src.features.application_features import derive_application_features
from src.features.woe_binning import infer_feature_dtypes

HASH_CHUNK_BYTES = 8 * 1024 * 1024


@dataclass(frozen=True)
class Populations:
    """Labeled frames, the shared column-type map and the population counts.

    `test` and `secondary` are None unless `prepare_populations` was called with
    include_test=True.
    """

    train: pd.DataFrame
    val: pd.DataFrame
    dtype_map: dict[str, str]
    counts: dict[str, int]
    test: pd.DataFrame | None = None
    secondary: pd.DataFrame | None = None
    split_rows: dict[str, int] = field(default_factory=dict)


def _with_int_target(df: pd.DataFrame) -> pd.DataFrame:
    """Labeled rows carry a nullable Int64 target; scikit-learn needs a plain int."""
    if df["target"].isna().any():
        raise ValueError("a labeled frame has a missing target")
    return df.assign(target=df["target"].astype(int))


def prepare_populations(raw: pd.DataFrame, config: dict, *, include_test: bool = False) -> Populations:
    """Build train and validation (and, if asked, both test blocks) from raw rows."""
    kept, n_unparseable = drop_unparseable_rows(raw, config)
    derived = derive_application_features(kept)
    dtype_map = infer_feature_dtypes(derived)

    labeled_all = add_performance_window_label(derived, config)
    counts = {"raw_rows": len(raw), "unparseable_dropped": n_unparseable, **population_counts(labeled_all)}
    labeled = split_populations(labeled_all, config)["labeled"]
    train, val, test = time_split(labeled, config)
    split_rows = {"train": len(train), "validation": len(val)}

    if not include_test:
        return Populations(
            train=_with_int_target(train), val=_with_int_target(val),
            dtype_map=dtype_map, counts=counts, split_rows=split_rows,
        )

    secondary = label_secondary_block(derived, config)
    if not test.empty and not secondary.empty:
        if secondary["issue_d_parsed"].min() <= test["issue_d_parsed"].max():
            raise ValueError("the secondary test block overlaps the primary test block")
    split_rows = {**split_rows, "test_primary": len(test), "test_secondary": len(secondary)}
    return Populations(
        train=_with_int_target(train), val=_with_int_target(val),
        dtype_map=dtype_map, counts=counts, split_rows=split_rows,
        test=_with_int_target(test), secondary=_with_int_target(secondary),
    )


def file_sha256(path: str | Path) -> str:
    """SHA-256 of a file, read in chunks so a 1.6 GB CSV does not need to fit in memory."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()
