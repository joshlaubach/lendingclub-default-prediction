"""Leakage audit, performance-window labeling, and time-based splitting.

The label is 1 when a loan charges off with its last payment inside
`performance_window.months` of `issue_d`. A loan is only labeled once that window
plus `maturity_buffer_months` has elapsed before `data_cutoff_date`, so recent loans
are not called good just because the charge-off has not been recorded yet.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

IDENTIFIER_COLUMNS = ["id", "member_id", "url"]
LABEL_COLUMNS = {"issue_d", "issue_d_parsed", "loan_status", "months_elapsed", "resolved", "target"}


def _screen_decisions(config: dict, decision: str) -> dict[str, str]:
    return {
        item["column"]: item["reason"]
        for item in config.get("screen_decisions", [])
        if item["decision"] == decision
    }


def tag_columns(columns: list[str], config: dict) -> pd.DataFrame:
    """Classify every raw column as leakage / excluded / screened / kept, for the audit report.

    `screened` columns were flagged by the empirical screen and dropped on review;
    the reason comes from `screen_decisions` in the config.
    """
    leakage = set(config["leakage_columns"])
    excluded = {item["column"]: item["reason"] for item in config["excluded_features"]}
    screened = _screen_decisions(config, "drop")

    rows = []
    for col in columns:
        if col in leakage:
            rows.append({"column": col, "status": "leakage", "reason": "post-origination field"})
        elif col in excluded:
            rows.append({"column": col, "status": "excluded", "reason": excluded[col]})
        elif col in screened:
            rows.append({"column": col, "status": "screened", "reason": screened[col]})
        else:
            rows.append({"column": col, "status": "kept", "reason": ""})
    return pd.DataFrame(rows)


def drop_leakage_and_excluded(df: pd.DataFrame, config: dict, include_screened: bool = True) -> pd.DataFrame:
    """Drop curated leakage and policy-excluded columns, and optionally the screen's drops."""
    drop_cols = set(config["leakage_columns"]) | {
        item["column"] for item in config["excluded_features"]
    }
    if include_screened:
        drop_cols |= set(_screen_decisions(config, "drop"))
    drop_cols &= set(df.columns)
    return df.drop(columns=list(drop_cols))


def months_between(later: pd.Series, earlier: pd.Series) -> pd.Series:
    """Whole calendar months from `earlier` to `later` (month granularity, like months_elapsed)."""
    return (later.dt.year - earlier.dt.year) * 12 + (later.dt.month - earlier.dt.month)


def add_performance_window_label(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Add issue_d_parsed, months_elapsed, resolved, and target columns.

    Needs `last_pymnt_d`, so call it before the leakage columns are dropped. The
    column is only read here; drop_leakage_and_excluded removes it afterwards.

    resolved: months_elapsed >= window months + maturity buffer. The buffer covers
    the lag between a borrower's last payment and the Charged Off status.

    target: 1 if the loan is in bad_labels and either has no last_pymnt_d (never
    paid) or made its last payment within the window; 0 for good_labels and for
    bad_labels whose last payment came after the window. NaN for any status in
    neither list (legacy "Does not meet the credit policy" loans), which are
    dropped from the resolved population rather than silently mapped.
    """
    pw = config["performance_window"]
    date_col = pw["date_column"]
    cutoff = pd.Timestamp(pw["data_cutoff_date"])
    window_months = pw["months"]
    buffer_months = pw.get("maturity_buffer_months", 0)

    out = df.copy()
    out["issue_d_parsed"] = pd.to_datetime(out[date_col], format="%b-%Y", errors="coerce")

    elapsed = (cutoff.year - out["issue_d_parsed"].dt.year) * 12 + (
        cutoff.month - out["issue_d_parsed"].dt.month
    )
    out["months_elapsed"] = elapsed
    out["resolved"] = elapsed >= window_months + buffer_months

    last_pymnt = pd.to_datetime(out["last_pymnt_d"], format="%b-%Y", errors="coerce")
    to_last_pymnt = months_between(last_pymnt, out["issue_d_parsed"])
    paid_within_window = last_pymnt.isna() | (to_last_pymnt <= window_months)

    status_col = config["target"]["raw_column"]
    bad_labels = set(config["target"]["bad_labels"])
    good_labels = set(config["target"]["good_labels"])
    is_bad = out[status_col].isin(bad_labels)

    target = pd.Series(pd.NA, index=out.index, dtype="Int64")
    target[out[status_col].isin(good_labels)] = 0
    target[is_bad] = paid_within_window[is_bad].astype(int)
    out["target"] = target

    return out


def drop_unparseable_rows(df: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, int]:
    """Drop rows whose issue date cannot be parsed, and return (kept rows, number dropped).

    The raw accepted-loans CSV ends with blank footer rows (33 of them) that have no
    issue date, so they can be neither labeled nor split by time.
    """
    date_col = config["performance_window"]["date_column"]
    parsed = pd.to_datetime(df[date_col], format="%b-%Y", errors="coerce")
    keep = parsed.notna()
    return df[keep].copy(), int((~keep).sum())


def population_counts(df: pd.DataFrame) -> dict[str, int]:
    """Count rows by label status, for a frame that went through add_performance_window_label.

    resolved: old enough to label. labeled: resolved and has a 0/1 target.
    legacy_unlabeled: resolved but the status is in neither label list.
    unresolved: not yet old enough. labeled + legacy_unlabeled + unresolved == raw.
    """
    resolved = df["resolved"].eq(True)
    has_target = df["target"].notna()
    counts = {
        "raw": len(df),
        "resolved": int(resolved.sum()),
        "labeled": int((resolved & has_target).sum()),
        "legacy_unlabeled": int((resolved & ~has_target).sum()),
        "unresolved": int(df["resolved"].eq(False).sum()),
    }
    parts = counts["labeled"] + counts["legacy_unlabeled"] + counts["unresolved"]
    if parts != counts["raw"]:
        raise AssertionError(f"population counts do not add up: {parts} != {counts['raw']}")
    return counts


def split_populations(df: pd.DataFrame, config: dict) -> dict[str, pd.DataFrame]:
    """Split into labeled, legacy (resolved but no valid label), and unresolved populations.

    Unresolved rows get a missing target: a loan too young to label has no valid 0/1
    outcome, so a computed value must not travel with it (LBL-04). Legacy rows are
    kept apart so they do not enter the unresolved live book.
    """
    resolved = df["resolved"].eq(True)
    has_target = df["target"].notna()
    unresolved = df[~resolved].copy()
    unresolved["target"] = pd.array([pd.NA] * len(unresolved), dtype="Int64")
    return {
        "labeled": df[resolved & has_target].copy(),
        "legacy": df[resolved & ~has_target].copy(),
        "unresolved": unresolved,
    }


def split_resolved_unresolved(df: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (labeled, unresolved) from split_populations. Legacy rows are in neither."""
    parts = split_populations(df, config)
    return parts["labeled"], parts["unresolved"]


def label_secondary_block(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Label the secondary out-of-time block and return its labeled rows (ADR-007).

    Takes raw rows (before labeling), reuses add_performance_window_label with the
    secondary maturity buffer, and keeps loans issued from `secondary_test.start` to
    `secondary_test.end` inclusive that are resolved and have a target.
    """
    sec = config["secondary_test"]
    window = {**config["performance_window"], "maturity_buffer_months": sec["maturity_buffer_months"]}
    labeled = add_performance_window_label(df, {**config, "performance_window": window})
    start = pd.Timestamp(sec["start"] + "-01")
    end = pd.Timestamp(sec["end"] + "-01")
    issued = labeled["issue_d_parsed"]
    in_block = (issued >= start) & (issued <= end)
    return labeled[in_block & labeled["resolved"] & labeled["target"].notna()].copy()


def restrict_training_window(train: pd.DataFrame, start: str) -> pd.DataFrame:
    """Keep training rows issued in month `start` ("YYYY-MM") or later."""
    cutoff = pd.Timestamp(start + "-01")
    return train[train["issue_d_parsed"] >= cutoff].copy()


def time_split(labeled_df: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split the labeled population into train/val/test by issue_d year."""
    split_cfg = config["split"]
    year = labeled_df["issue_d_parsed"].dt.year

    train_start, train_end = split_cfg["train_years"]
    train = labeled_df[(year >= train_start) & (year <= train_end)].copy()
    val = labeled_df[year == split_cfg["validation_year"]].copy()
    test = labeled_df[year == split_cfg["test_year"]].copy()
    return train, val, test


def default_rate_by_issue_month(df: pd.DataFrame, config: dict, buffer_months: int = 0) -> pd.DataFrame:
    """Default rate and loan count per issue month, for loans past window + buffer.

    With buffer_months=0 the rate falls as issue dates approach the cutoff, because
    recent bad loans are not yet Charged Off. The month where it starts to fall
    sets the maturity buffer.
    """
    window = {**config["performance_window"], "maturity_buffer_months": buffer_months}
    labeled = add_performance_window_label(df, {**config, "performance_window": window})
    labeled = labeled[labeled["resolved"] & labeled["target"].notna()]
    grouped = labeled.groupby("issue_d_parsed")["target"]
    return pd.DataFrame(
        {"n_loans": grouped.size(), "default_rate": grouped.apply(lambda t: t.astype(float).mean())}
    )


def buffer_sensitivity(df: pd.DataFrame, config: dict, buffers: list[int], year: int) -> pd.DataFrame:
    """Loan count and default rate for issue year `year` under each maturity buffer."""
    rows = []
    for b in buffers:
        monthly = default_rate_by_issue_month(df, config, b)
        in_year = monthly[monthly.index.year == year]
        n = int(in_year["n_loans"].sum())
        rate = float((in_year["default_rate"] * in_year["n_loans"]).sum() / n) if n else float("nan")
        rows.append({
            "buffer_months": b,
            "last_issue_month": in_year.index.max().strftime("%Y-%m") if n else None,
            "n_loans": n,
            "default_rate": rate,
        })
    return pd.DataFrame(rows).set_index("buffer_months")


def screen_leakage(train: pd.DataFrame, sample: int = 300_000, seed: int = 0) -> pd.DataFrame:
    """Empirical leakage screen on the labeled training split.

    For every candidate column: share missing, default rate (%) when missing vs
    present, and single-feature AUC. Numeric AUC uses the raw values with missing
    rows dropped. Categorical AUC encodes each level by its default rate measured
    on the other half of the sample, so rare levels cannot inflate it. AUC is
    folded to max(auc, 1 - auc): 0.5 is no signal and 1.0 is a perfect separator.
    """
    from sklearn.metrics import roc_auc_score

    frame = train.sample(min(sample, len(train)), random_state=seed)
    y = frame["target"].astype(int)
    half = np.random.default_rng(seed).random(len(frame)) < 0.5

    def fold(auc: float) -> float:
        return max(auc, 1 - auc)

    rows = []
    for col in frame.columns:
        if col in LABEL_COLUMNS:
            continue
        x = frame[col]
        missing = x.isna()
        row = {
            "column": col,
            "pct_missing": round(missing.mean() * 100, 2),
            "default_rate_if_missing": round(y[missing].mean() * 100, 1) if missing.any() else np.nan,
            "default_rate_if_present": round(y[~missing].mean() * 100, 1) if (~missing).any() else np.nan,
            "auc": np.nan,
        }
        if pd.api.types.is_numeric_dtype(x):
            ok = ~missing
            if ok.sum() > 100 and y[ok].nunique() == 2 and x[ok].nunique() > 1:
                row["auc"] = fold(roc_auc_score(y[ok], x[ok]))
        else:
            x_str = x.fillna("__MISSING__").astype(str)
            rate = y[half].groupby(x_str[half]).mean()
            enc = x_str[~half].map(rate).fillna(y[half].mean())
            if y[~half].nunique() == 2 and enc.nunique() > 1:
                row["auc"] = fold(roc_auc_score(y[~half], enc))
        rows.append(row)
    return pd.DataFrame(rows).set_index("column")


def flag_screen(screen: pd.DataFrame, auc_threshold: float = 0.60, gap_threshold: float = 3.0,
                min_missing_pct: float = 1.0) -> pd.DataFrame:
    """Flag columns for human review: high stand-alone AUC or outcome-linked missingness.

    The defaults are review thresholds, well below the level (AUC near 0.75 and up)
    where a column is likely leaking. They exist so a person looks at the strongest
    columns and writes down why each one is kept or dropped.

    The `mths_since_*` columns are exempt from the missingness rule: Notebook 1
    shows a null there means the event never happened.
    """
    gap = (screen["default_rate_if_missing"] - screen["default_rate_if_present"]).abs()
    high_auc = screen["auc"] >= auc_threshold
    tracks_outcome = (
        (gap >= gap_threshold)
        & (screen["pct_missing"] >= min_missing_pct)
        & (screen["pct_missing"] <= 100 - min_missing_pct)
        & ~screen.index.str.startswith("mths_since")
    )
    out = screen.assign(missing_gap=gap.round(1), flag_auc=high_auc, flag_missing=tracks_outcome)
    return out[high_auc | tracks_outcome]


def build_review_table(flagged: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Attach the config's decision and reason to each flagged column.

    A flagged column with no entry in `screen_decisions` is marked UNREVIEWED, so
    the notebook can refuse to continue until a person has decided.
    """
    decisions = {item["column"]: item for item in config.get("screen_decisions", [])}
    out = flagged.copy()
    out["decision"] = [decisions.get(c, {}).get("decision", "UNREVIEWED") for c in out.index]
    out["reason"] = [decisions.get(c, {}).get("reason", "") for c in out.index]
    return out
