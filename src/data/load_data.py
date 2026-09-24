"""Config loading and raw LendingClub CSV loading."""

from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(config_path: str | Path = PROJECT_ROOT / "config" / "config.yaml") -> dict:
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_accepted_loans(config: dict, downcast: bool = False) -> pd.DataFrame:
    """Read the accepted-loans CSV. downcast=True stores float64 columns as float32."""
    path = PROJECT_ROOT / config["paths"]["raw_data"]
    df = pd.read_csv(path, low_memory=False)
    if downcast:
        for col in df.select_dtypes("float64"):
            df[col] = df[col].astype("float32")
    return df


def load_rejected_loans(config: dict) -> pd.DataFrame:
    path = PROJECT_ROOT / config["paths"]["raw_data_rejected"]
    return pd.read_csv(path, low_memory=False)
