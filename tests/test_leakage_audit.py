import numpy as np
import pandas as pd

from src.data.leakage_audit import (
    add_performance_window_label,
    drop_leakage_and_excluded,
    split_resolved_unresolved,
    build_review_table,
    flag_screen,
    screen_leakage,
    tag_columns,
    time_split,
)


def test_tag_columns_classifies_leakage_excluded_kept(config):
    columns = ["loan_amnt", "total_pymnt", "zip_code", "dti"]
    tags = tag_columns(columns, config)
    tags = tags.set_index("column")["status"]

    assert tags["total_pymnt"] == "leakage"
    assert tags["zip_code"] == "excluded"
    assert tags["loan_amnt"] == "kept"
    assert tags["dti"] == "kept"


def test_drop_leakage_and_excluded_removes_correct_columns(config):
    df = pd.DataFrame({"loan_amnt": [1], "total_pymnt": [2], "zip_code": ["190xx"], "dti": [3]})
    out = drop_leakage_and_excluded(df, config)
    assert set(out.columns) == {"loan_amnt", "dti"}


def _synthetic_loans() -> pd.DataFrame:
    # Cutoff is 2018-12-31, window is 24 months, maturity buffer is 6 months.
    return pd.DataFrame(
        {
            "issue_d": ["Jan-2015"] * 4 + ["Jan-2018", "Jul-2016", "Jun-2016", "Jan-2015"],
            "loan_status": [
                "Charged Off", "Fully Paid", "Default", "Charged Off", "Current",
                "Fully Paid", "Fully Paid", "Charged Off",
            ],
            "last_pymnt_d": [
                "Jun-2015",  # paid 5 months, then charged off -> bad
                "Jan-2017",
                "Jan-2017",  # Default, last payment at month 24 -> bad (inclusive)
                "Feb-2017",  # charged off after paying 25 months -> survived the window
                "Feb-2018",
                "Jan-2017",
                "Jan-2017",
                None,  # never paid -> bad
            ],
        }
    )


def test_label_is_one_only_when_last_payment_is_inside_the_window(config):
    out = add_performance_window_label(_synthetic_loans(), config)

    assert out.loc[0, "target"] == 1
    assert out.loc[1, "target"] == 0
    assert out.loc[2, "target"] == 1
    assert out.loc[3, "target"] == 0
    assert out.loc[7, "target"] == 1


def test_resolved_requires_window_plus_buffer(config):
    out = add_performance_window_label(_synthetic_loans(), config)

    assert out.loc[0, "resolved"]
    assert not out.loc[4, "resolved"]  # Jan-2018: 11 months elapsed
    assert not out.loc[5, "resolved"]  # Jul-2016: 29 months, one short of 30
    assert out.loc[6, "resolved"]  # Jun-2016: exactly 30 months


def test_label_adds_only_the_documented_columns(config):
    df = _synthetic_loans()
    out = add_performance_window_label(df, config)
    assert set(out.columns) - set(df.columns) == {"issue_d_parsed", "months_elapsed", "resolved", "target"}


def test_split_resolved_unresolved_drops_unlabeled_status(config):
    df = pd.DataFrame(
        {
            "issue_d": ["Jan-2015", "Jan-2015"],
            "loan_status": ["Charged Off", "Does not meet the credit policy. Status:Fully Paid"],
            "last_pymnt_d": ["Jun-2015", "Jun-2015"],
        }
    )
    labeled_raw = add_performance_window_label(df, config)
    labeled, unresolved = split_resolved_unresolved(labeled_raw, config)

    assert len(labeled) == 1
    assert labeled.iloc[0]["target"] == 1
    # The unmapped status is resolved (window elapsed) but unlabeled -> falls into "unresolved".
    assert len(unresolved) == 1


def test_time_split_partitions_by_issue_year(config):
    df = pd.DataFrame(
        {
            "issue_d": ["Jan-2010", "Jan-2015", "Jan-2016"],
            "loan_status": ["Fully Paid", "Fully Paid", "Fully Paid"],
            "last_pymnt_d": ["Jan-2012", "Jan-2017", "Jan-2018"],
        }
    )
    labeled, _ = split_resolved_unresolved(add_performance_window_label(df, config), config)
    train, val, test = time_split(labeled, config)

    assert len(train) == 1 and train.iloc[0]["issue_d"] == "Jan-2010"
    assert len(val) == 1 and val.iloc[0]["issue_d"] == "Jan-2015"
    assert len(test) == 1 and test.iloc[0]["issue_d"] == "Jan-2016"


def test_screen_flags_near_perfect_predictor_and_outcome_linked_missingness(config):
    rng = np.random.default_rng(0)
    n = 4000
    y = rng.integers(0, 2, n)
    df = pd.DataFrame(
        {
            "target": y,
            "leaky": y + rng.normal(0, 0.05, n),
            "noise": rng.normal(size=n),
            "null_if_good": np.where(y == 1, rng.normal(size=n), np.nan),
            "mths_since_thing": np.where(y == 1, rng.normal(size=n), np.nan),
        }
    )
    flagged = flag_screen(screen_leakage(df))

    assert "leaky" in flagged.index
    assert "null_if_good" in flagged.index
    assert "noise" not in flagged.index
    assert "mths_since_thing" not in flagged.index  # exempt by name


def test_review_table_marks_undecided_columns(config):
    flagged = pd.DataFrame({"auc": [0.9, 0.8]}, index=["a", "b"])
    cfg = {**config, "screen_decisions": [{"column": "a", "decision": "drop", "reason": "leak"}]}
    table = build_review_table(flagged, cfg)

    assert table.loc["a", "decision"] == "drop"
    assert table.loc["b", "decision"] == "UNREVIEWED"
