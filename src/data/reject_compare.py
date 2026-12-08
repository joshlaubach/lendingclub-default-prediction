"""By-year comparison of accepted and rejected applicants on the shared fields (ADR-008).

The rejected-applications file has eight columns and no outcome, so this is a
description of who was approved, not a correction for it. Fields compared: credit
score (FICO for accepted loans, Risk_Score for rejected ones), DTI, amount requested
and employment length.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REJECTED_COLUMNS = [
    "Amount Requested", "Application Date", "Risk_Score", "Debt-To-Income Ratio", "Employment Length",
]
DEFAULT_CHUNKSIZE = 1_000_000
LONG_EMPLOYMENT = "10+ years"
SHORT_EMPLOYMENT = "< 1 year"
SUMMARY_COLUMNS = [
    "n", "risk_score_median", "risk_score_share_present", "dti_median", "amount_median",
    "emp_present_share", "emp_10plus_share", "emp_lt1_share",
]


def parse_dti(values: pd.Series) -> pd.Series:
    """Convert DTI to float. Accepts numbers and strings such as "10.5%"; bad values become NaN."""
    if pd.api.types.is_numeric_dtype(values):
        return values.astype(float)
    cleaned = values.astype("string").str.strip().str.rstrip("%").str.strip()
    return pd.to_numeric(cleaned, errors="coerce").astype(float)


def _clean_employment(values: pd.Series) -> pd.Series:
    """Trim employment-length strings and turn blanks and "n/a" into missing."""
    text = values.astype("string").str.strip()
    return text.mask(text.str.lower().isin(["n/a", "na", ""]))


def _standardize(year, risk_score, dti, amount, employment) -> pd.DataFrame:
    """Common compact frame: numeric columns as float32 and employment as three flags.

    Flags keep memory small when 27.6M rejected rows are held at once.
    """
    emp = _clean_employment(employment)
    return pd.DataFrame({
        "year": year,
        "risk_score": pd.to_numeric(risk_score, errors="coerce").astype("float32"),
        "dti": parse_dti(dti).astype("float32"),
        "amount": pd.to_numeric(amount, errors="coerce").astype("float32"),
        "emp_present": emp.notna().to_numpy(),
        "emp_10plus": (emp == LONG_EMPLOYMENT).fillna(False).to_numpy(dtype=bool),
        "emp_lt1": (emp == SHORT_EMPLOYMENT).fillna(False).to_numpy(dtype=bool),
    })


def _frame_stats(frame: pd.DataFrame) -> pd.Series:
    """Summary statistics of one year's applicants (columns already standardized)."""
    return pd.Series({
        "n": len(frame),
        "risk_score_median": frame["risk_score"].median(),
        "risk_score_share_present": frame["risk_score"].notna().mean(),
        "dti_median": frame["dti"].median(),
        "amount_median": frame["amount"].median(),
        "emp_present_share": frame["emp_present"].mean(),
        "emp_10plus_share": frame["emp_10plus"].mean(),
        "emp_lt1_share": frame["emp_lt1"].mean(),
    })


def _summarize_by_year(frame: pd.DataFrame) -> pd.DataFrame:
    rows = {int(year): _frame_stats(group) for year, group in frame.groupby("year")}
    out = pd.DataFrame.from_dict(rows, orient="index", columns=SUMMARY_COLUMNS)
    out.index.name = "year"
    out["n"] = out["n"].astype(int)
    return out.sort_index()


def summarize_rejected(path: str | Path, chunksize: int = DEFAULT_CHUNKSIZE) -> pd.DataFrame:
    """Per application year statistics of the rejected-applications CSV, read in chunks.

    Reads only the five needed columns. Rows with an unparseable application date
    are skipped.
    """
    pieces = []
    for chunk in pd.read_csv(path, usecols=REJECTED_COLUMNS, chunksize=chunksize):
        dates = pd.to_datetime(chunk["Application Date"], errors="coerce")
        standard = _standardize(
            dates.dt.year, chunk["Risk_Score"], chunk["Debt-To-Income Ratio"],
            chunk["Amount Requested"], chunk["Employment Length"],
        )
        pieces.append(standard[standard["year"].notna()])
    if not pieces:
        return pd.DataFrame(columns=SUMMARY_COLUMNS).rename_axis("year")
    return _summarize_by_year(pd.concat(pieces, ignore_index=True))


def summarize_accepted(df: pd.DataFrame) -> pd.DataFrame:
    """Same statistics for accepted loans: fico_score, dti, loan_amnt and emp_length by issue year.

    `df` needs issue_d ("%b-%Y"), fico_score (see derive_application_features), dti,
    loan_amnt and emp_length.
    """
    issued = pd.to_datetime(df["issue_d"], format="%b-%Y", errors="coerce")
    standard = _standardize(
        issued.dt.year, df["fico_score"], df["dti"], df["loan_amnt"], df["emp_length"]
    )
    return _summarize_by_year(standard[standard["year"].notna()])


def compare_populations(accepted_summary: pd.DataFrame, rejected_summary: pd.DataFrame) -> pd.DataFrame:
    """Join the two summaries by year, with an `_accepted` / `_rejected` suffix on each statistic.

    Adds approval_rate, the accepted share of all applications that year, and
    risk_score_median_gap, accepted minus rejected, for years where both exist.
    """
    joined = accepted_summary.add_suffix("_accepted").join(
        rejected_summary.add_suffix("_rejected"), how="outer"
    )
    n_accepted = joined["n_accepted"].fillna(0)
    total = n_accepted + joined["n_rejected"].fillna(0)
    joined["approval_rate"] = (n_accepted / total).where(total > 0, np.nan)
    joined["risk_score_median_gap"] = (
        joined["risk_score_median_accepted"] - joined["risk_score_median_rejected"]
    )
    return joined.sort_index()
