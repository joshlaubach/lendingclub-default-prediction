import numpy as np
import pandas as pd

from src.features.woe_binning import fit_woe, transform
from src.models.train_logistic import train_logistic
import pytest

from src.pipeline.score import (
    InputError, assign_risk_tier, required_columns, score_application_batch, score_legacy_batch,
)
from src.serving.scorer import ArtifactScorer


def synthetic_loans(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "dti": rng.uniform(0, 40, n),
        "grade": rng.choice(["A", "B", "C", "D"], n),
    })
    logit = -2.0 + 0.08 * df["dti"] + 1.0 * df["grade"].isin(["C", "D"])
    df["target"] = rng.binomial(1, 1 / (1 + np.exp(-logit)))
    return df


def test_assign_risk_tier_boundaries_are_inclusive_on_the_low_edge(config):
    boundaries = config["scoring"]["risk_tier_boundaries"]
    labels = config["scoring"]["risk_tier_labels"]
    edge = boundaries[1]  # the first Low/Medium boundary, e.g. 0.08
    tiers = assign_risk_tier(pd.Series([edge - 1e-6, edge, edge + 1e-6]), config)
    assert list(tiers.astype(str)) == [labels[0], labels[0], labels[1]]


def test_assign_risk_tier_covers_the_full_probability_range(config):
    tiers = assign_risk_tier(pd.Series([0.0, 1.0]), config)
    assert not tiers.isna().any()


def test_score_batch_runs_the_real_pipeline_end_to_end(config):
    dtype_map = {"dti": "numeric", "grade": "categorical"}
    train = synthetic_loans(n=4000, seed=0)
    val = synthetic_loans(n=2000, seed=1)
    woe_map, iv_summary = fit_woe(train, config, dtype_map)
    assert iv_summary["kept"].any(), "synthetic features should pass the real IV screen"

    train_woe = transform(train, woe_map)
    train_woe["target"] = train["target"].to_numpy()
    val_woe = transform(val, woe_map)
    val_woe["target"] = val["target"].to_numpy()
    lr_result = train_logistic(train_woe, val_woe)

    new_loans = synthetic_loans(n=500, seed=2)
    scored = score_legacy_batch(new_loans, lr_result, woe_map, config)

    assert list(scored.columns) == ["predicted_pd", "risk_tier"]
    assert len(scored) == len(new_loans)
    assert scored.index.equals(new_loans.index)
    assert scored["predicted_pd"].between(0, 1).all()
    assert set(scored["risk_tier"]) <= set(config["scoring"]["risk_tier_labels"])


def test_score_batch_ranks_higher_grade_loans_riskier(config):
    """C/D-grade borrowers were built with a real elevated log-odds, so the fitted
    pipeline should predict a higher PD for them on average."""
    dtype_map = {"dti": "numeric", "grade": "categorical"}
    train = synthetic_loans(n=4000, seed=0)
    val = synthetic_loans(n=2000, seed=1)
    woe_map, _ = fit_woe(train, config, dtype_map)
    train_woe = transform(train, woe_map)
    train_woe["target"] = train["target"].to_numpy()
    val_woe = transform(val, woe_map)
    val_woe["target"] = val["target"].to_numpy()
    lr_result = train_logistic(train_woe, val_woe)

    new_loans = synthetic_loans(n=1000, seed=2)
    scored = score_legacy_batch(new_loans, lr_result, woe_map, config)
    high_risk = new_loans["grade"].isin(["C", "D"]).to_numpy()
    assert scored.loc[high_risk, "predicted_pd"].mean() > scored.loc[~high_risk, "predicted_pd"].mean()


# Application-time scoring: a hand-written three-input artifact in the exported JSON form.

def app_scorer() -> ArtifactScorer:
    return ArtifactScorer({
        "schema_version": "1",
        "intercept": -2.0,
        "calibration": {"method": "none"},
        "features": [
            {"name": "fico_score", "column": "fico_score_woe", "type": "numeric", "coefficient": -1.0,
             "edges": ["-inf", 680.0, 720.0, "inf"], "bin_woe": [-0.5, 0.0, 0.6], "missing_woe": 0.0,
             "reference_woe": 0.0},
            {"name": "dti", "column": "dti_woe", "type": "numeric", "coefficient": -1.0,
             "edges": ["-inf", 20.0, "inf"], "bin_woe": [0.3, -0.4], "missing_woe": 0.0, "reference_woe": 0.0},
            {"name": "purpose", "column": "purpose_woe", "type": "categorical", "coefficient": -1.0,
             "category_to_bin": {"car": "car", "debt_consolidation": "debt_consolidation"},
             "bin_woe": {"car": 0.2, "debt_consolidation": -0.1}, "other_woe": 0.0, "missing_woe": 0.0,
             "reference_woe": 0.0},
        ],
        "metadata": {"input_schema": {
            "fico_score": {"type": "numeric", "min": 660.0, "max": 850.0},
            "dti": {"type": "numeric", "min": 0.0, "max": 40.0},
            "purpose": {"type": "categorical", "categories": ["car", "debt_consolidation"]},
        }},
    })


def app_rows(**changes) -> pd.DataFrame:
    df = pd.DataFrame({
        "fico_range_low": [660.0, 740.0], "fico_range_high": [664.0, 744.0],
        "dti": [30.0, 5.0], "purpose": ["debt_consolidation", "car"],
        "earliest_cr_line": ["Sep-2005", "Jan-1990"], "issue_d": ["Mar-2015", "Mar-2015"],
    })
    for col, values in changes.items():
        df[col] = values
    return df


def test_required_columns_replace_fico_score_with_its_range():
    assert required_columns(app_scorer()) == ["fico_range_low", "fico_range_high", "dti", "purpose"]


def test_application_scoring_returns_pd_tier_and_reasons_in_input_order(config):
    scored, warnings = score_application_batch(app_rows(), app_scorer(), config)
    assert warnings == []
    assert list(scored.columns) == ["predicted_pd", "risk_tier", "reason_1", "reason_2", "reason_3"]
    assert scored["predicted_pd"].iloc[0] > scored["predicted_pd"].iloc[1]
    assert scored.loc[0, "reason_1"] == "credit score"
    assert scored.loc[1, "reason_3"] == ""


@pytest.mark.parametrize("frame, message", [
    (app_rows().iloc[0:0], "no rows"),
    (app_rows().drop(columns="dti"), "missing required columns: dti"),
    (app_rows(dti=["high", 5.0]), "dti: non-numeric"),
    (app_rows(dti=[float("inf"), 5.0]), "dti: infinite"),
    (app_rows(dti=[-1.0, 5.0]), "dti: negative"),
    (app_rows(fico_range_low=[200.0, 740.0]), "fico_range_low: outside the FICO range"),
    (app_rows(earliest_cr_line=["2005-09", "Jan-1990"]), "earliest_cr_line: dates not in Mon-YYYY form"),
])
def test_application_scoring_rejects_unusable_input(config, frame, message):
    with pytest.raises(InputError, match=message):
        score_application_batch(frame, app_scorer(), config)


def test_missing_values_score_without_error(config):
    scored, _ = score_application_batch(app_rows(dti=[None, 5.0], purpose=[None, "car"]), app_scorer(), config)
    assert scored["predicted_pd"].between(0, 1).all()


def test_unseen_category_and_out_of_range_value_are_scored_with_warnings(config):
    scored, warnings = score_application_batch(app_rows(purpose=["boat", "car"], dti=[55.0, 5.0]), app_scorer(), config)
    assert len(scored) == 2
    assert any("purpose" in w and "'boat'" in w for w in warnings)
    assert any("dti" in w and "outside the training range" in w for w in warnings)
