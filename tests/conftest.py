import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.load_data import load_config


@pytest.fixture
def config():
    return load_config()


# Shared setup for the finalize and test-evaluation tests (synthetic data only).
import copy  # noqa: E402
from dataclasses import dataclass  # noqa: E402

import yaml  # noqa: E402

from src.data.load_data import load_config as _load_config  # noqa: E402
from tests.synthetic_loans import make_raw_loans  # noqa: E402

DEFAULT_FINAL = {
    "version": "pd-test-v1", "feature_set": "compact",
    "training_window_start": "2007-06", "calibration": "intercept_shift",
}


@dataclass
class PipelineEnv:
    config_path: Path
    config: dict
    models_dir: Path
    out_dir: Path
    raw: "pd.DataFrame"


def build_env(root: Path, mp: pytest.MonkeyPatch, final: dict | None) -> PipelineEnv:
    """A temporary config, raw-data stand-in and patched loaders under `root`.

    `final` is the final_model section. None writes an unset section (every value null),
    independent of what the shipped config holds.
    """
    import pandas as pd

    root.mkdir(parents=True, exist_ok=True)
    config = copy.deepcopy(_load_config())
    raw_file = root / "raw.csv"
    raw_file.write_text("synthetic stand-in for the raw file\n", encoding="utf-8")
    config["paths"]["raw_data"] = str(raw_file)
    config["evaluation"]["n_bootstrap"] = 20
    config["model_selection"]["gbm_grid"] = {"learning_rate": [0.1], "max_depth": [3], "min_child_samples": [50]}
    if final is None:
        config["final_model"] = {key: None for key in DEFAULT_FINAL}
    else:
        config["final_model"] = {**DEFAULT_FINAL, **final}
    config_path = root / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    raw = make_raw_loans()
    loader = lambda cfg, downcast=False: raw.copy()  # noqa: E731
    for module in ("src.pipeline.finalize", "src.pipeline.evaluate_test"):
        mp.setattr(f"{module}.load_accepted_loans", loader)
    return PipelineEnv(config_path, config, root / "models", root / "out", raw)


@pytest.fixture
def pipeline_env(tmp_path, monkeypatch):
    return build_env(tmp_path, monkeypatch, DEFAULT_FINAL)


@pytest.fixture(autouse=True)
def _isolated_attempt_ledger(tmp_path, monkeypatch):
    """No test may read or write the real test-evaluation attempt ledger."""
    monkeypatch.setattr("src.pipeline.evaluate_test.DEFAULT_LEDGER_DIR", tmp_path / "default_ledger")
