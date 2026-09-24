"""Effect of DTI on default, estimated with a logistic outcome model.

The model is a logistic regression (unpenalized, fitted with statsmodels) of default on a spline in DTI, log income, the
adjustment controls, and the DTI x log-income interaction. The effect of a `step`-point
increase in DTI is reported at fixed income levels as a log-odds change, a risk
difference, and a risk ratio, each averaged over the borrowers in the sample
(standardization). Uncertainty comes from a bootstrap that refits the model on resampled rows.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.preprocessing import SplineTransformer, StandardScaler

# Adjustment sets. Income is always in the model (it carries the interaction), so a set
# lists only the extra controls.
ADJUSTMENT_SETS = {
    "primary": ["emp_length", "fico_range_low", "earliest_cr_line_age"],
    "without FICO score": ["emp_length", "earliest_cr_line_age"],
    "without credit history age": ["emp_length", "fico_range_low"],
    "income only": [],
}

METRICS = ["log_odds_change", "risk_difference", "risk_ratio", "baseline_risk"]


@dataclass
class OutcomeModel:
    spline: SplineTransformer
    scaler: StandardScaler
    params: np.ndarray  # intercept first, then one coefficient per column of the scaled design matrix
    std_errors: np.ndarray  # model-based standard errors, same order as `params`
    controls: list[str]
    income_center: float


def fit_spline(dti: pd.Series, n_knots: int) -> SplineTransformer:
    """Spline basis for DTI, fixed once so bootstrap refits share the same knots."""
    return SplineTransformer(n_knots=n_knots, degree=3, extrapolation="constant").fit(dti.to_frame("dti"))


def design_matrix(spline, dti, log_income, controls: np.ndarray) -> np.ndarray:
    # B-spline columns sum to 1, which duplicates the intercept (and, times log income, the
    # log-income term). The first column is dropped so the unpenalized fit is identifiable.
    basis = spline.transform(pd.DataFrame({"dti": dti}))[:, 1:]
    return np.column_stack([basis, log_income, basis * log_income[:, None], controls])


def fit_outcome_model(frame: pd.DataFrame, controls: list[str], spline, income_center: float,
                      rows: np.ndarray | None = None) -> OutcomeModel:
    rows = np.arange(len(frame)) if rows is None else rows
    x = design_matrix(
        spline,
        frame["dti"].to_numpy()[rows],
        np.log(frame["annual_inc"].to_numpy()[rows]) - income_center,
        frame[controls].to_numpy()[rows],
    )
    scaler = StandardScaler().fit(x)
    result = sm.Logit(frame["default"].to_numpy()[rows], sm.add_constant(scaler.transform(x))).fit(disp=0, maxiter=100)
    if not result.mle_retvals["converged"]:
        raise RuntimeError("the outcome model did not converge")
    return OutcomeModel(spline, scaler, result.params, result.bse, controls, income_center)


def _log_odds(fitted: OutcomeModel, x: np.ndarray) -> np.ndarray:
    return fitted.params[0] + fitted.scaler.transform(x) @ fitted.params[1:]


def _predict(fitted: OutcomeModel, dti, income, controls) -> np.ndarray:
    log_income = np.full(len(dti), np.log(income) - fitted.income_center)
    x = design_matrix(fitted.spline, dti, log_income, controls)
    return 1 / (1 + np.exp(-_log_odds(fitted, x)))


def estimate_effects(fitted: OutcomeModel, frame: pd.DataFrame, incomes: list[float], step: float,
                     dti_cap: float, rows: np.ndarray | None = None) -> pd.DataFrame:
    """Effect of a `step`-point DTI increase at each income, averaged over the sample.

    Only borrowers with DTI at most `dti_cap - step` are used, so the raised DTI stays
    inside the range the model was fitted on.
    """
    rows = np.arange(len(frame)) if rows is None else rows
    dti = frame["dti"].to_numpy()[rows]
    keep = dti <= dti_cap - step
    dti = dti[keep]
    controls = frame[fitted.controls].to_numpy()[rows][keep]

    out = []
    for income in incomes:
        p_lo = _predict(fitted, dti, income, controls)
        p_hi = _predict(fitted, dti + step, income, controls)
        logit = lambda p: np.log(p / (1 - p))
        out.append({
            "income": income,
            "baseline_risk": p_lo.mean(),
            "risk_difference": (p_hi - p_lo).mean(),
            "risk_ratio": p_hi.mean() / p_lo.mean(),
            "log_odds_change": (logit(p_hi) - logit(p_lo)).mean(),
        })
    return pd.DataFrame(out).set_index("income")


def bootstrap_effects(frame: pd.DataFrame, controls: list[str], cfg: dict, dti_cap: float,
                      spline, income_center: float) -> pd.DataFrame:
    """One row per (resample, income) plus the high-minus-low income gap in risk difference."""
    rng = np.random.default_rng(cfg["seed"])
    n = len(frame)
    incomes = cfg["income_levels"]
    draws = []
    for b in range(cfg["n_bootstrap"]):
        rows = rng.integers(0, n, n)
        fitted = fit_outcome_model(frame, controls, spline, income_center, rows)
        est = estimate_effects(fitted, frame, incomes, cfg["dti_step"], dti_cap, rows).reset_index()
        est["resample"] = b
        draws.append(est)
    return pd.concat(draws, ignore_index=True)


def summarize_bootstrap(point: pd.DataFrame, draws: pd.DataFrame, confidence: float) -> pd.DataFrame:
    """Point estimate from the full sample and percentile intervals from the resamples."""
    alpha = (1 - confidence) / 2
    rows = []
    for income, group in draws.groupby("income"):
        for metric in METRICS:
            lo, hi = group[metric].quantile([alpha, 1 - alpha])
            rows.append({"income": income, "metric": metric, "estimate": point.loc[income, metric],
                         "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def income_gap(draws: pd.DataFrame, point: pd.DataFrame, confidence: float) -> dict:
    """Risk difference at the highest income minus the lowest, with its interval."""
    lo_inc, hi_inc = point.index.min(), point.index.max()
    wide = draws.pivot(index="resample", columns="income", values="risk_difference")
    gap = wide[hi_inc] - wide[lo_inc]
    alpha = (1 - confidence) / 2
    low, high = gap.quantile([alpha, 1 - alpha])
    return {
        "from_income": lo_inc, "to_income": hi_inc,
        "estimate": point.loc[hi_inc, "risk_difference"] - point.loc[lo_inc, "risk_difference"],
        "ci_low": low, "ci_high": high,
    }


def e_value(rr: float) -> float:
    """Minimum strength of association an unmeasured confounder needs with both DTI and
    default to fully explain away a risk ratio `rr` (VanderWeele and Ding, 2017)."""
    rr = max(rr, 1 / rr)
    return float(rr + np.sqrt(rr * (rr - 1)))


def e_value_for_interval(rr: float, ci_low: float, ci_high: float) -> tuple[float, float]:
    """E-value for the point estimate and for the interval end closest to no effect."""
    bound = ci_low if rr >= 1 else ci_high
    crosses_null = ci_low <= 1 <= ci_high
    return e_value(rr), (1.0 if crosses_null else e_value(bound))


def dose_response(fitted: OutcomeModel, frame: pd.DataFrame, incomes: list[float],
                  grid: np.ndarray) -> pd.DataFrame:
    """Mean predicted default probability at each DTI value on `grid`, at each income."""
    controls = frame[fitted.controls].to_numpy()
    rows = []
    for income in incomes:
        for value in grid:
            p = _predict(fitted, np.full(len(frame), value), income, controls)
            rows.append({"income": income, "dti": value, "default_probability": p.mean()})
    return pd.DataFrame(rows)


def format_effects(summary: pd.DataFrame) -> pd.DataFrame:
    """One readable row per income: each effect with its interval, risk differences in percentage points."""
    def cell(metric, scale=1.0, digits=3):
        s = summary[summary["metric"] == metric].set_index("income")
        return s.apply(lambda r: f"{r.estimate * scale:.{digits}f} ({r.ci_low * scale:.{digits}f} to {r.ci_high * scale:.{digits}f})", axis=1)

    baseline = summary[summary["metric"] == "baseline_risk"].set_index("income")["estimate"]
    table = pd.DataFrame({
        "baseline default rate": baseline.map(lambda v: f"{v:.1%}"),
        "log-odds change": cell("log_odds_change"),
        "risk difference (pp)": cell("risk_difference", 100, 2),
        "risk ratio": cell("risk_ratio", 1, 2),
    })
    table.index = [f"${v / 1000:,.0f}k" for v in table.index]
    table.index.name = "annual income"
    return table


def curve_table(fitted: OutcomeModel, grid: np.ndarray, incomes: list[float], controls_row: np.ndarray,
                h: float = 0.5) -> pd.DataFrame:
    """Fitted log-odds of default and its slope across DTI, at fixed income and controls.

    The slope is the change in log-odds per extra DTI point, from a central difference of
    half-width `h`. The controls are held at `controls_row` (their sample means), so only
    the shape is meaningful, not the level.
    """
    def logodds(values, income):
        log_income = np.full(len(values), np.log(income) - fitted.income_center)
        x = design_matrix(fitted.spline, values, log_income, np.tile(controls_row, (len(values), 1)))
        return _log_odds(fitted, x)

    rows = []
    for income in incomes:
        level = logodds(grid, income)
        slope = (logodds(grid + h, income) - logodds(grid - h, income)) / (2 * h)
        rows.append(pd.DataFrame({"income": income, "dti": grid, "log_odds": level, "slope": slope}))
    return pd.concat(rows, ignore_index=True)


def bootstrap_curves(frame: pd.DataFrame, controls: list[str], cfg: dict, spline, income_center: float,
                     grid: np.ndarray, incomes: list[float]) -> pd.DataFrame:
    """Refit on resampled rows and record the curve and slope each time."""
    rng = np.random.default_rng(cfg["seed"])
    n = len(frame)
    controls_row = frame[controls].mean().to_numpy()
    draws = []
    for b in range(cfg["n_bootstrap"]):
        rows = rng.integers(0, n, n)
        fitted = fit_outcome_model(frame, controls, spline, income_center, rows)
        draws.append(curve_table(fitted, grid, incomes, controls_row).assign(resample=b))
    return pd.concat(draws, ignore_index=True)


def summarize_curves(point: pd.DataFrame, draws: pd.DataFrame, confidence: float) -> pd.DataFrame:
    """Point curve with percentile bands, one row per (income, DTI value)."""
    alpha = (1 - confidence) / 2
    out = point.set_index(["income", "dti"])[["log_odds", "slope"]].copy()
    grouped = draws.groupby(["income", "dti"])
    for metric in ("log_odds", "slope"):
        out[f"{metric}_low"] = grouped[metric].quantile(alpha)
        out[f"{metric}_high"] = grouped[metric].quantile(1 - alpha)
    return out.reset_index()
