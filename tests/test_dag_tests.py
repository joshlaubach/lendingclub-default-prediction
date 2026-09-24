import numpy as np
import pandas as pd

from src.causal.dag import build_dag
from src.causal.dag_tests import (
    bootstrap_partial_corr,
    implied_independencies,
    partial_corr,
    prepare_dag_frame,
    rank_columns,
    verdict,
)


def test_implied_independencies_matches_the_dag():
    claims = implied_independencies(build_dag())
    pairs = {frozenset((r.x, r.y)): r.given for r in claims.itertuples()}

    assert len(claims) == 14
    assert pairs[frozenset(("emp_length", "dti"))] == ["annual_inc"]
    assert pairs[frozenset(("earliest_cr_line_age", "default"))] == ["fico_range_low"]
    # Adjacent pairs and the latent node are never tested.
    assert frozenset(("dti", "default")) not in pairs
    assert not any("unobserved_credit_need" in p for p in pairs)


def test_partial_corr_removes_a_mediated_link():
    rng = np.random.default_rng(0)
    z = rng.normal(size=5000)
    x = z + rng.normal(scale=0.5, size=5000)
    y = z + rng.normal(scale=0.5, size=5000)

    assert np.corrcoef(x, y)[0, 1] > 0.7
    assert abs(partial_corr(x, y, z.reshape(-1, 1))) < 0.05


def test_bootstrap_interval_contains_the_point_estimate():
    rng = np.random.default_rng(1)
    frame = pd.DataFrame({"a": rng.normal(size=2000)})
    frame["b"] = frame["a"] + rng.normal(size=2000)
    point, lo, hi = bootstrap_partial_corr(rank_columns(frame), "a", "b", [], 50, 0.95, 0)

    assert lo <= point <= hi


def test_verdict_uses_the_whole_interval():
    assert verdict(-0.02, 0.03, 0.05) == "supported"
    assert verdict(0.06, 0.09, 0.05) == "contradicted"
    assert verdict(-0.09, -0.06, 0.05) == "contradicted"
    assert verdict(0.04, 0.07, 0.05) == "inconclusive"


def test_prepare_dag_frame_builds_credit_age_and_drops_missing():
    df = pd.DataFrame({
        "emp_length": ["10+ years", None],
        "annual_inc": [50000.0, 60000.0],
        "dti": [10.0, 12.0],
        "earliest_cr_line": ["Jan-2000", "Jan-2005"],
        "issue_d": ["Jan-2010", "Jan-2010"],
        "fico_range_low": [700.0, 690.0],
        "inq_last_6mths": [0.0, 1.0],
        "target": [0, 1],
    })
    out = prepare_dag_frame(df)

    assert len(out) == 1
    assert abs(out["earliest_cr_line_age"].iloc[0] - 10.0) < 0.05
    assert out["emp_length"].iloc[0] == 10
