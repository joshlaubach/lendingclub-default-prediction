import numpy as np
import pandas as pd

from src.features.woe_binning import fit_woe, transform
from src.models.train_logistic import train_logistic
from src.pipeline.score import assign_risk_tier, score_batch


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
    scored = score_batch(new_loans, lr_result, woe_map, config)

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
    scored = score_batch(new_loans, lr_result, woe_map, config)
    high_risk = new_loans["grade"].isin(["C", "D"]).to_numpy()
    assert scored.loc[high_risk, "predicted_pd"].mean() > scored.loc[~high_risk, "predicted_pd"].mean()
