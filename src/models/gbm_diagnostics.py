"""Diagnostics for the LightGBM models (Notebook 07).

The fit itself is in `train_gbm.py`. This module holds the checks around it: which raw
columns match the logistic regression's inputs, how much each feature contributes, and how
the models compare on AUC.
"""

from __future__ import annotations

import pandas as pd

WOE_SUFFIX = "_woe"


def screened_raw_columns(woe_columns: list[str], lr_feature_columns: list[str]) -> list[str]:
    """Raw column names behind the WOE features the logistic regression uses.

    `woe_columns` are the columns of the WOE training file, with or without the target.
    They must be the same set as the model's `lr_feature_columns`, otherwise the WOE files
    and the saved model come from different runs and an error is raised.
    """
    woe_features = [c for c in woe_columns if c != "target"]
    if sorted(woe_features) != sorted(lr_feature_columns):
        only_file = sorted(set(woe_features) - set(lr_feature_columns))
        only_model = sorted(set(lr_feature_columns) - set(woe_features))
        raise ValueError(
            f"WOE file and logistic regression disagree. Only in the file: {only_file}. Only in the model: {only_model}."
        )
    bad = [c for c in woe_features if not c.endswith(WOE_SUFFIX)]
    if bad:
        raise ValueError(f"columns without the '{WOE_SUFFIX}' suffix: {bad}")
    return [c[: -len(WOE_SUFFIX)] for c in woe_features]


def importance_table(model) -> pd.DataFrame:
    """Gain and split count per feature, largest gain first.

    Gain is the total improvement in the training loss from all splits on the feature.
    `gain_share` is its share of the total gain. The split count is how often the feature
    was used, which favors columns with many distinct values.
    """
    booster = model.booster_
    table = pd.DataFrame({
        "gain": booster.feature_importance("gain"),
        "splits": booster.feature_importance("split"),
    }, index=pd.Index(booster.feature_name(), name="feature"))
    total = table["gain"].sum()
    table["gain_share"] = table["gain"] / total if total > 0 else 0.0
    return table.sort_values("gain", ascending=False)


def comparison_table(results: dict[str, dict]) -> pd.DataFrame:
    """Train and validation AUC per model, with the validation gap to the first model."""
    table = pd.DataFrame({
        name: {"train_auc": r["train_auc"], "val_auc": r["val_auc"]} for name, r in results.items()
    }).T
    table["val_gap_to_first"] = table["val_auc"] - table["val_auc"].iloc[0]
    return table
