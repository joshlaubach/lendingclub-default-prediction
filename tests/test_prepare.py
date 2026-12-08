import numpy as np
import pandas as pd

from src.pipeline.prepare import file_sha256, prepare_populations

LEGACY = "Does not meet the credit policy. Status:Fully Paid"


def _raw() -> pd.DataFrame:
    """One loan per population, plus a legacy-status loan and a blank footer row."""
    rows = [
        # issue_d, loan_status, last_pymnt_d
        ("Jan-2013", "Fully Paid", "Jan-2016"),    # train, good
        ("Jun-2014", "Charged Off", "Mar-2015"),   # train, bad (last payment in window)
        ("Mar-2015", "Fully Paid", "Mar-2018"),    # validation, good
        ("Oct-2015", "Charged Off", None),         # validation, bad (never paid)
        ("Feb-2016", "Fully Paid", "Feb-2019"),    # primary test
        ("Sep-2016", "Charged Off", "Jan-2017"),   # secondary test (0-month buffer)
        ("Jun-2018", "Current", "Dec-2018"),       # unresolved
        ("Jun-2010", LEGACY, "Jun-2013"),          # legacy, resolved but unlabeled
        (np.nan, np.nan, np.nan),                  # blank footer row
    ]
    df = pd.DataFrame(rows, columns=["issue_d", "loan_status", "last_pymnt_d"])
    n = len(df)
    df["fico_range_low"] = np.linspace(660, 760, n)
    df["fico_range_high"] = df["fico_range_low"] + 4
    df["earliest_cr_line"] = "Jan-2000"
    df["loan_amnt"] = np.linspace(5000, 30000, n)
    df["grade"] = list("ABCDEFGAB")
    return df


def test_counts_cover_every_raw_row(config):
    pops = prepare_populations(_raw(), config)
    c = pops.counts
    assert c["raw_rows"] == 9
    assert c["unparseable_dropped"] == 1
    assert c["labeled"] + c["legacy_unlabeled"] + c["unresolved"] + c["unparseable_dropped"] == c["raw_rows"]
    assert c["legacy_unlabeled"] == 1


def test_selection_stage_does_not_build_the_test_blocks(config):
    pops = prepare_populations(_raw(), config)
    assert pops.test is None and pops.secondary is None
    assert set(pops.split_rows) == {"train", "validation"}


def test_train_and_validation_have_plain_int_targets(config):
    pops = prepare_populations(_raw(), config)
    assert pops.train["target"].tolist() == [0, 1]
    assert pops.val["target"].tolist() == [0, 1]
    assert pops.train["target"].dtype == int


def test_derived_features_are_present_and_typed_numeric(config):
    pops = prepare_populations(_raw(), config)
    assert {"fico_score", "credit_history_months"} <= set(pops.train.columns)
    assert pops.dtype_map["fico_score"] == "numeric"
    assert pops.dtype_map["credit_history_months"] == "numeric"
    assert pops.dtype_map["grade"] == "categorical"


def test_include_test_builds_both_blocks_without_overlap(config):
    pops = prepare_populations(_raw(), config, include_test=True)
    assert pops.test["issue_d"].tolist() == ["Feb-2016"]
    assert pops.secondary["issue_d"].tolist() == ["Sep-2016"]
    assert pops.secondary["target"].tolist() == [1]
    assert pops.split_rows["test_primary"] == 1 and pops.split_rows["test_secondary"] == 1


def test_input_frame_is_not_changed(config):
    raw = _raw()
    before = raw.copy()
    prepare_populations(raw, config, include_test=True)
    pd.testing.assert_frame_equal(raw, before)


def test_file_sha256_matches_hashlib(tmp_path):
    import hashlib

    path = tmp_path / "data.bin"
    payload = b"abc" * 5_000_000
    path.write_bytes(payload)
    assert file_sha256(path) == hashlib.sha256(payload).hexdigest()
