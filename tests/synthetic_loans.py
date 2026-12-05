"""A synthetic raw accepted-loans frame for the finalize and test-evaluation tests.

Issue dates run from January 2010 to December 2016, so the train, validation, primary test
(January to June 2016) and secondary test (July to December 2016) populations all contain
both classes. Numeric columns are float32, as `load_accepted_loans(downcast=True)` returns.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PURPOSES = ["debt_consolidation", "credit_card", "home_improvement", "car", "small_business", "other"]
HOMES = ["RENT", "MORTGAGE", "OWN"]
STATES = ["CA", "NY", "TX", "FL", "IL", "WA", "GA", "OH", "MA", "CO"]
EMP_LENGTHS = ["< 1 year", "2 years", "5 years", "10+ years"]
SUB_GRADES = ["A1", "B1", "B3", "C2", "D4"]
GRADE_OF = {"A1": "A", "B1": "B", "B3": "B", "C2": "C", "D4": "D"}


def _issue_dates(n: int, rng: np.random.Generator) -> pd.Series:
    months = pd.period_range("2010-01", "2016-12", freq="M")
    chosen = months[rng.integers(0, len(months), n)]
    return pd.Series(chosen.strftime("%b-%Y"))


def make_raw_loans(n: int = 9000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    fico = rng.normal(700, 30, n).clip(620, 840).round()
    dti = rng.gamma(4.0, 4.5, n).clip(0, 45)
    income = rng.lognormal(11.0, 0.5, n)
    loan_amnt = rng.choice(np.arange(2000, 36000, 1000), n).astype(float)
    sub_grade = rng.choice(SUB_GRADES, n, p=[0.15, 0.25, 0.25, 0.2, 0.15])
    risk = (-2.3 - 0.012 * (fico - 700) + 0.03 * dti + 0.00002 * loan_amnt
            + 0.2 * np.array([SUB_GRADES.index(s) for s in sub_grade]))
    bad = rng.random(n) < 1.0 / (1.0 + np.exp(-risk))

    df = pd.DataFrame({
        "issue_d": _issue_dates(n, rng),
        "loan_status": np.where(bad, "Charged Off", "Fully Paid"),
        "last_pymnt_d": "Jan-2018",
        "fico_range_low": fico,
        "fico_range_high": fico + 4,
        "earliest_cr_line": rng.choice(["Jan-1995", "Mar-2001", "Aug-2005", "Feb-1988"], n),
        "annual_inc": income,
        "dti": dti,
        "loan_amnt": loan_amnt,
        "term": rng.choice([" 36 months", " 60 months"], n, p=[0.75, 0.25]),
        "purpose": rng.choice(PURPOSES, n),
        "emp_length": rng.choice(EMP_LENGTHS, n),
        "revol_util": rng.uniform(0, 100, n),
        "inq_last_6mths": rng.poisson(0.8, n).astype(float),
        "delinq_2yrs": rng.poisson(0.3, n).astype(float),
        "acc_open_past_24mths": rng.poisson(3.0, n).astype(float),
        "home_ownership": rng.choice(HOMES, n, p=[0.45, 0.45, 0.10]),
        "addr_state": rng.choice(STATES, n),
        "grade": [GRADE_OF[s] for s in sub_grade],
        "sub_grade": sub_grade,
        "int_rate": 7.0 + 2.0 * np.array([SUB_GRADES.index(s) for s in sub_grade]) + rng.normal(0, 0.3, n),
        "installment": loan_amnt / 30.0,
        "verification_status": rng.choice(["Verified", "Not Verified"], n),
        "open_acc": rng.poisson(10, n).astype(float),
        "total_acc": rng.poisson(25, n).astype(float),
        "pub_rec": rng.poisson(0.1, n).astype(float),
    })
    # A charged-off loan with no last payment date never paid, so its label is 1.
    df.loc[bad, "last_pymnt_d"] = None
    for col in ("revol_util", "emp_length", "annual_inc", "acc_open_past_24mths"):
        df.loc[rng.random(n) < 0.04, col] = np.nan
    for col in df.select_dtypes("float64"):
        df[col] = df[col].astype("float32")
    return df
