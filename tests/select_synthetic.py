"""Synthetic raw-loans frame and temp config shared by the selection tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.data.load_data import load_config

PURPOSES = ["debt_consolidation", "credit_card", "other", "small_business"]
SUB_GRADES = [f"{g}{i}" for g in "ABC" for i in range(1, 6)]
STATES = ["CA", "NY", "TX", "IL", "WA", "FL"]


def synthetic_raw(n: int = 9000, seed: int = 0) -> pd.DataFrame:
    """Loans issued 2008 to 2015 with a footer-free frame and risk that depends on the inputs."""
    rng = np.random.default_rng(seed)
    months = pd.period_range("2008-01", "2015-12", freq="M")
    issued = pd.PeriodIndex(rng.choice(months, n))
    fico = rng.normal(690, 35, n).round()
    dti = rng.gamma(4, 5, n)
    sub_idx = np.clip(((760 - fico) / 12 + rng.normal(0, 2, n)).astype(int), 0, len(SUB_GRADES) - 1)
    logit = -2.2 - 0.025 * (fico - 690) + 0.03 * (dti - 20) + 0.01 * rng.normal(size=n)
    bad = rng.random(n) < 1 / (1 + np.exp(-logit))
    issue_ts = issued.to_timestamp()
    last = issue_ts + pd.to_timedelta(np.where(bad, 200, 900), unit="D")
    df = pd.DataFrame({
        "issue_d": issue_ts.strftime("%b-%Y"),
        "loan_status": np.where(bad, "Charged Off", "Fully Paid"),
        "last_pymnt_d": pd.Series(last).dt.strftime("%b-%Y").to_numpy(),
        "fico_range_low": fico, "fico_range_high": fico + 4,
        "earliest_cr_line": (issue_ts - pd.to_timedelta(rng.integers(1000, 9000, n), unit="D")).strftime("%b-%Y"),
        "annual_inc": rng.lognormal(11, 0.5, n), "dti": dti,
        "loan_amnt": rng.integers(2, 35, n) * 1000.0,
        "term": rng.choice([" 36 months", " 60 months"], n),
        "purpose": rng.choice(PURPOSES, n),
        "emp_length": rng.choice(["< 1 year", "3 years", "10+ years", None], n),
        "revol_util": rng.uniform(0, 100, n), "inq_last_6mths": rng.poisson(1, n).astype(float),
        "delinq_2yrs": rng.poisson(0.3, n).astype(float), "acc_open_past_24mths": rng.poisson(3, n).astype(float),
        "home_ownership": rng.choice(["RENT", "OWN", "MORTGAGE"], n),
        "open_acc": rng.poisson(10, n).astype(float), "pub_rec": rng.poisson(0.1, n).astype(float),
        "grade": [SUB_GRADES[i][0] for i in sub_idx], "sub_grade": [SUB_GRADES[i] for i in sub_idx],
        "int_rate": 6 + sub_idx * 1.1, "installment": rng.normal(400, 100, n),
        "funded_amnt": rng.integers(2, 35, n) * 1000.0,
        "verification_status": rng.choice(["Verified", "Not Verified"], n),
        "addr_state": rng.choice(STATES, n),
    })
    return df


def make_config_file(tmp_path: Path, raw_file: Path, *, gbm: bool = False) -> Path:
    """Write a fast copy of the real config: few bootstraps, a short C grid, a 1-setting GBM grid."""
    config = load_config()
    config["paths"].update({"raw_data": str(raw_file), "models_dir": str(tmp_path / "no_models")})
    sel = config["model_selection"]
    sel["n_bootstrap"] = 20
    sel["c_grid"] = [0.01, 1.0]
    sel["gbm_grid"] = {"learning_rate": [0.2], "max_depth": [2], "min_child_samples": [50]}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path
