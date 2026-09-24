"""Weight-of-Evidence binning and Information Value screening.

Fully automatic: equal-frequency initial bins for numeric variables (train
data only), adjacent-bin merging for low population or non-monotonic WOE, and
direct per-category WOE for categorical variables with rare categories
grouped into an "other" bin. No hand-picked domain boundaries (see notebook
05 for a post-hoc comparison of the FICO bins this produces against
conventional scorecard thresholds).

Missingness gets its own WOE bin per variable and is exempt from the
population-merge threshold. Collapsing it into another bin would destroy
information (missingness in credit data is often itself predictive).
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

MISSING_BIN = "__MISSING__"
OTHER_BIN = "__OTHER__"
EPS = 1e-6

NON_FEATURE_COLUMNS = {
    "issue_d", "issue_d_parsed", "loan_status", "months_elapsed", "resolved", "target",
}
# Unstructured free text is out of scope for WOE binning without NLP work.
TEXT_COLUMNS = {"emp_title", "desc", "title"}


def infer_feature_dtypes(df: pd.DataFrame) -> dict[str, str]:
    """Classify every candidate column as numeric/categorical.

    Must be called on the full pre-split dataset, not a single split: several
    LendingClub columns (verification_status_joint, sec_app_*, *_joint) were
    only populated after joint applications launched, so they're entirely
    NaN and therefore misinferred as float64 in an early-years-only
    split like train (2007-2014). Classifying from the full data avoids that.
    """
    cols = [c for c in df.columns if c not in NON_FEATURE_COLUMNS and c not in TEXT_COLUMNS]
    return {
        c: ("numeric" if pd.api.types.is_numeric_dtype(df[c]) else "categorical") for c in cols
    }


def get_candidate_columns(
    df: pd.DataFrame, dtype_map: dict[str, str] | None = None
) -> tuple[list[str], list[str]]:
    """Split candidate columns into (numeric, categorical).

    Pass dtype_map (from infer_feature_dtypes on the full pre-split data) to
    avoid split-dependent dtype inference; falls back to inferring from `df`
    directly (fine for a df that already has full type diversity, e.g. tests)."""
    if dtype_map is None:
        dtype_map = infer_feature_dtypes(df)
    cols = [c for c in df.columns if c in dtype_map]
    numeric_cols = [c for c in cols if dtype_map[c] == "numeric"]
    categorical_cols = [c for c in cols if dtype_map[c] == "categorical"]
    return numeric_cols, categorical_cols


def _bin_stats(bad_counts: pd.Series, good_counts: pd.Series, total_bad: int, total_good: int) -> pd.DataFrame:
    bad_dist = (bad_counts + EPS) / (total_bad + EPS)
    good_dist = (good_counts + EPS) / (total_good + EPS)
    woe = np.log(good_dist / bad_dist)
    return pd.DataFrame({"bad": bad_counts, "good": good_counts, "woe": woe})


def _fit_numeric_edges(
    values: pd.Series, target: pd.Series, n_bins: int, min_pct: float, enforce_monotone: bool = True
) -> np.ndarray:
    non_null = values.dropna()
    total = len(values)

    try:
        edges = np.unique(
            pd.qcut(non_null, n_bins, duplicates="drop", retbins=True)[1]
        )
    except ValueError:
        edges = np.array([non_null.min(), non_null.max()])
    edges = edges.astype(float)
    edges[0] = -np.inf
    edges[-1] = np.inf

    def bin_counts(edges: np.ndarray) -> pd.DataFrame:
        codes = pd.cut(values, bins=edges, labels=False, include_lowest=True)
        tmp = pd.DataFrame({"bin": codes, "target": target})
        tmp = tmp.dropna(subset=["bin"])
        grp = tmp.groupby("bin")["target"]
        pop_pct = tmp.groupby("bin").size() / total
        return pd.DataFrame({"bad": grp.sum(), "good": grp.count() - grp.sum(), "pop_pct": pop_pct})

    # Merge adjacent bins under the population threshold.
    while len(edges) > 2:
        stats = bin_counts(edges)
        under = stats.index[stats["pop_pct"] < min_pct]
        if len(under) == 0:
            break
        bad_idx = int(under[0])
        drop_pos = bad_idx + 1 if bad_idx == 0 else bad_idx
        edges = np.delete(edges, drop_pos)

    # Merge adjacent bins to enforce a monotonic WOE trend.
    while enforce_monotone and len(edges) > 2:
        stats = bin_counts(edges)
        if len(stats) < 2:
            break
        total_bad, total_good = target.sum(), (target == 0).sum()
        woe = _bin_stats(stats["bad"], stats["good"], total_bad, total_good)["woe"].to_numpy()
        diffs = np.diff(woe)
        monotonic = np.all(diffs >= 0) or np.all(diffs <= 0)
        if monotonic:
            break
        violation_pos = int(np.argmax(diffs[:-1] * diffs[1:] < 0)) if len(diffs) > 1 else 0
        edges = np.delete(edges, violation_pos + 1)

    return edges


def fit_numeric_variable(
    series: pd.Series, target: pd.Series, n_bins: int, min_pct: float, enforce_monotone: bool = True
) -> dict:
    edges = _fit_numeric_edges(series, target, n_bins, min_pct, enforce_monotone)
    codes = pd.cut(series, bins=edges, labels=False, include_lowest=True)

    total_bad, total_good = int(target.sum()), int((target == 0).sum())
    tmp = pd.DataFrame({"bin": codes, "target": target}).dropna(subset=["bin"])
    grp = tmp.groupby("bin")["target"]
    stats = _bin_stats(grp.sum(), grp.count() - grp.sum(), total_bad, total_good)
    bin_woe = stats["woe"].to_dict()

    missing_mask = series.isna()
    if missing_mask.any():
        m_bad = int(target[missing_mask].sum())
        m_good = int(missing_mask.sum() - m_bad)
        missing_woe = float(_bin_stats(pd.Series([m_bad]), pd.Series([m_good]), total_bad, total_good)["woe"].iloc[0])
    else:
        missing_woe = 0.0

    good_dist_sum = (stats["good"] + EPS) / (total_good + EPS)
    bad_dist_sum = (stats["bad"] + EPS) / (total_bad + EPS)
    iv = float(((good_dist_sum - bad_dist_sum) * stats["woe"]).sum())
    if missing_mask.any():
        m_good_dist = (m_good + EPS) / (total_good + EPS)
        m_bad_dist = (m_bad + EPS) / (total_bad + EPS)
        iv += float((m_good_dist - m_bad_dist) * missing_woe)

    return {
        "type": "numeric",
        "edges": edges,
        "bin_woe": bin_woe,
        "missing_woe": missing_woe,
        "iv": iv,
    }


def fit_categorical_variable(series: pd.Series, target: pd.Series, min_pct: float) -> dict:
    total = len(series)
    total_bad, total_good = int(target.sum()), int((target == 0).sum())

    value_counts = series.value_counts(dropna=True)
    rare = value_counts.index[(value_counts / total) < min_pct]
    category_to_bin = {cat: (OTHER_BIN if cat in rare else cat) for cat in value_counts.index}

    mapped = series.map(category_to_bin)
    tmp = pd.DataFrame({"bin": mapped, "target": target}).dropna(subset=["bin"])
    grp = tmp.groupby("bin")["target"]
    stats = _bin_stats(grp.sum(), grp.count() - grp.sum(), total_bad, total_good)
    bin_woe = stats["woe"].to_dict()

    missing_mask = series.isna()
    if missing_mask.any():
        m_bad = int(target[missing_mask].sum())
        m_good = int(missing_mask.sum() - m_bad)
        missing_woe = float(_bin_stats(pd.Series([m_bad]), pd.Series([m_good]), total_bad, total_good)["woe"].iloc[0])
    else:
        missing_woe = 0.0

    good_dist_sum = (stats["good"] + EPS) / (total_good + EPS)
    bad_dist_sum = (stats["bad"] + EPS) / (total_bad + EPS)
    iv = float(((good_dist_sum - bad_dist_sum) * stats["woe"]).sum())
    if missing_mask.any():
        m_good_dist = (m_good + EPS) / (total_good + EPS)
        m_bad_dist = (m_bad + EPS) / (total_bad + EPS)
        iv += float((m_good_dist - m_bad_dist) * missing_woe)

    return {
        "type": "categorical",
        "category_to_bin": category_to_bin,
        "bin_woe": bin_woe,
        "missing_woe": missing_woe,
        "other_woe": bin_woe.get(OTHER_BIN, 0.0),
        "iv": iv,
    }


def fit_woe(
    train_df: pd.DataFrame, config: dict, dtype_map: dict[str, str] | None = None
) -> tuple[dict, pd.DataFrame]:
    """Fit WOE bins on train data only, screen by IV, return (woe_map, iv_summary).

    Pass dtype_map (see infer_feature_dtypes) computed from the full
    pre-split data to avoid misclassifying columns that are all-NaN in train."""
    woe_cfg = config["woe"]
    n_bins, min_pct, iv_threshold = (
        woe_cfg["n_initial_bins"],
        woe_cfg["min_bin_population_pct"],
        woe_cfg["iv_drop_threshold"],
    )
    target = train_df["target"]
    numeric_cols, categorical_cols = get_candidate_columns(train_df, dtype_map)

    woe_map: dict = {"numeric": {}, "categorical": {}}
    iv_rows = []

    for col in numeric_cols:
        info = fit_numeric_variable(train_df[col], target, n_bins, min_pct)
        iv_rows.append({"column": col, "type": "numeric", "iv": info["iv"]})
        if info["iv"] >= iv_threshold:
            woe_map["numeric"][col] = info

    for col in categorical_cols:
        info = fit_categorical_variable(train_df[col], target, min_pct)
        iv_rows.append({"column": col, "type": "categorical", "iv": info["iv"]})
        if info["iv"] >= iv_threshold:
            woe_map["categorical"][col] = info

    iv_summary = pd.DataFrame(iv_rows).sort_values("iv", ascending=False).reset_index(drop=True)
    iv_summary["kept"] = iv_summary["iv"] >= iv_threshold
    return woe_map, iv_summary


def transform_numeric(series: pd.Series, info: dict) -> pd.Series:
    codes = pd.cut(series, bins=info["edges"], labels=False, include_lowest=True)
    woe_values = codes.map(info["bin_woe"])
    return woe_values.fillna(info["missing_woe"])


def transform_categorical(series: pd.Series, info: dict) -> pd.Series:
    mapped = series.map(info["category_to_bin"]).fillna(OTHER_BIN)
    woe_values = mapped.map(info["bin_woe"]).fillna(info["other_woe"])
    return woe_values.where(series.notna(), info["missing_woe"])


def transform(df: pd.DataFrame, woe_map: dict) -> pd.DataFrame:
    """Apply a fitted woe_map to any split (train/val/test) without refitting."""
    out = pd.DataFrame(index=df.index)
    for col, info in woe_map["numeric"].items():
        out[f"{col}_woe"] = transform_numeric(df[col], info)
    for col, info in woe_map["categorical"].items():
        out[f"{col}_woe"] = transform_categorical(df[col], info)
    return out


def save_woe_map(woe_map: dict, path: str | Path) -> None:
    with open(path, "wb") as f:
        pickle.dump(woe_map, f)


def load_woe_map(path: str | Path) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)
