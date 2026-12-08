import numpy as np
import pandas as pd

from src.data.reject_compare import (
    compare_populations,
    parse_dti,
    summarize_accepted,
    summarize_rejected,
)


def _write_rejected(path) -> None:
    pd.DataFrame({
        "Amount Requested": [1000, 3000, 5000, 7000, 9000],
        "Application Date": ["2014-01-05", "2014-06-10", "2015-02-01", "2015-03-01", "not a date"],
        "Loan Title": ["a", "b", "c", "d", "e"],
        "Risk_Score": [650.0, 700.0, np.nan, np.nan, 600.0],
        "Debt-To-Income Ratio": ["10%", "20.5%", "bad", "30%", "5%"],
        "Zip Code": ["100xx"] * 5,
        "State": ["NY"] * 5,
        "Employment Length": ["< 1 year", "10+ years", "n/a", "5 years", "1 year"],
        "Policy Code": [0] * 5,
    }).to_csv(path, index=False)


def _accepted() -> pd.DataFrame:
    return pd.DataFrame({
        "issue_d": ["Jan-2014", "Feb-2014", "Mar-2015"],
        "fico_score": [700.0, 720.0, 740.0],
        "dti": [10.0, 20.0, 15.0],
        "loan_amnt": [5000, 15000, 8000],
        "emp_length": ["10+ years", "< 1 year", None],
    })


def test_parse_dti_handles_percent_strings_and_garbage():
    out = parse_dti(pd.Series(["10.5%", " 20 %", "bad", None, "7"]))

    assert out.iloc[0] == 10.5
    assert out.iloc[1] == 20.0
    assert np.isnan(out.iloc[2])
    assert np.isnan(out.iloc[3])
    assert out.iloc[4] == 7.0


def test_parse_dti_passes_numeric_input_through():
    assert parse_dti(pd.Series([1, 2])).tolist() == [1.0, 2.0]


def test_summarize_rejected_reports_counts_and_medians_by_year(tmp_path):
    path = tmp_path / "rejected.csv"
    _write_rejected(path)

    out = summarize_rejected(path, chunksize=2)

    assert out["n"].to_dict() == {2014: 2, 2015: 2}
    assert out.loc[2014, "risk_score_median"] == 675.0
    assert out.loc[2014, "dti_median"] == 15.25
    assert out.loc[2014, "amount_median"] == 2000.0


def test_summarize_rejected_share_present_and_employment_shares(tmp_path):
    path = tmp_path / "rejected.csv"
    _write_rejected(path)

    out = summarize_rejected(path)

    assert out.loc[2015, "risk_score_share_present"] == 0.0
    assert np.isnan(out.loc[2015, "risk_score_median"])
    assert out.loc[2014, "emp_10plus_share"] == 0.5
    assert out.loc[2014, "emp_lt1_share"] == 0.5
    assert out.loc[2015, "emp_present_share"] == 0.5


def test_summarize_rejected_skips_rows_with_unparseable_dates(tmp_path):
    path = tmp_path / "rejected.csv"
    _write_rejected(path)

    out = summarize_rejected(path)

    assert out["n"].sum() == 4


def test_summarize_rejected_chunk_size_does_not_change_the_result(tmp_path):
    path = tmp_path / "rejected.csv"
    _write_rejected(path)

    pd.testing.assert_frame_equal(summarize_rejected(path, chunksize=1), summarize_rejected(path))


def test_summarize_rejected_on_header_only_file_returns_empty_frame(tmp_path):
    path = tmp_path / "empty.csv"
    pd.DataFrame(columns=[
        "Amount Requested", "Application Date", "Risk_Score", "Debt-To-Income Ratio", "Employment Length",
    ]).to_csv(path, index=False)

    out = summarize_rejected(path)

    assert out.empty
    assert out.index.name == "year"


def test_summarize_accepted_groups_by_issue_year():
    out = summarize_accepted(_accepted())

    assert out["n"].to_dict() == {2014: 2, 2015: 1}
    assert out.loc[2014, "risk_score_median"] == 710.0
    assert out.loc[2014, "amount_median"] == 10000.0
    assert out.loc[2014, "emp_10plus_share"] == 0.5
    assert out.loc[2015, "emp_present_share"] == 0.0


def test_compare_populations_computes_approval_rate_and_score_gap(tmp_path):
    path = tmp_path / "rejected.csv"
    _write_rejected(path)

    out = compare_populations(summarize_accepted(_accepted()), summarize_rejected(path))

    assert out.loc[2014, "approval_rate"] == 0.5
    assert out.loc[2014, "risk_score_median_gap"] == 35.0
    assert out.loc[2015, "approval_rate"] == 1 / 3
    assert np.isnan(out.loc[2015, "risk_score_median_gap"])


def test_compare_populations_keeps_years_present_in_only_one_summary():
    accepted = summarize_accepted(_accepted())
    rejected = accepted.rename(index={2014: 2013}).iloc[:1]

    out = compare_populations(accepted, rejected)

    assert list(out.index) == [2013, 2014, 2015]
    assert out.loc[2013, "approval_rate"] == 0.0
