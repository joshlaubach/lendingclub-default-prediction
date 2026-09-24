"""Batch scoring: load the WOE map + LR model (no refitting) and score raw
loan data end to end.

Risk tier boundaries are a hypothetical illustrative policy (there's no real
production threshold to draw on here, same caveat as the fairness audit's
approval threshold). They live in config.yaml under `scoring`, as fixed bands, not fit to
whatever population is being scored, so tiers stay comparable across scoring runs over time.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.features.woe_binning import load_woe_map, transform
from src.models.train_logistic import load_model

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_artifacts(config: dict) -> tuple[dict, dict]:
    models_dir = PROJECT_ROOT / config["paths"]["models_dir"]
    lr_result = load_model(models_dir / "lr_model_v1.pkl")
    woe_map = load_woe_map(models_dir / "woe_map_v1.pkl")
    return lr_result, woe_map


def assign_risk_tier(predicted_pd: pd.Series, config: dict) -> pd.Series:
    cfg = config["scoring"]
    return pd.cut(predicted_pd, bins=cfg["risk_tier_boundaries"], labels=cfg["risk_tier_labels"], include_lowest=True)


def score_batch(df_raw: pd.DataFrame, lr_result: dict, woe_map: dict, config: dict) -> pd.DataFrame:
    """Score raw loan rows: apply the fitted WOE transform, predict PD with
    the LR model, and assign a risk tier. Returns one row per input row."""
    df_woe = transform(df_raw, woe_map)
    predicted_pd = lr_result["model"].predict_proba(df_woe[lr_result["feature_columns"]])[:, 1]

    out = pd.DataFrame(index=df_raw.index)
    out["predicted_pd"] = predicted_pd
    out["risk_tier"] = assign_risk_tier(out["predicted_pd"], config).astype(str)
    return out
