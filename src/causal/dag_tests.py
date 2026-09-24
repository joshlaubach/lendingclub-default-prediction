"""Placebo tests of the hypothesized DAG in src/causal/dag.py.

A DAG implies that some pairs of observed variables are independent once a set of
others is held fixed. Each implied independence is tested with a rank-based partial
correlation: rank-transform the variables, regress both members of the pair on the
conditioning set, and correlate the residuals. A bootstrap interval around that
correlation is compared with a tolerance band. p-values are not used for the verdict
because at ~460k rows they reject nearly every claim regardless of size.
"""
from __future__ import annotations

import itertools

import networkx as nx
import numpy as np
import pandas as pd

from src.causal.propensity_matching import emp_length_to_years

LATENT = "unobserved_credit_need"


def observed_nodes(g: nx.DiGraph) -> list[str]:
    return [n for n in g if n != LATENT]


def implied_independencies(g: nx.DiGraph) -> pd.DataFrame:
    """Every non-adjacent observed pair, with its smallest d-separating set.

    Conditioning sets are drawn from observed nodes only, since the latent node cannot
    be measured. A d-separating set never conditions on a collider in a way that opens
    a path, so no test controls for a variable the DAG says would create a spurious link.
    """
    obs = observed_nodes(g)
    rows = []
    for x, y in itertools.combinations(obs, 2):
        if g.has_edge(x, y) or g.has_edge(y, x):
            continue
        rest = [n for n in obs if n not in (x, y)]
        for k in range(len(rest) + 1):
            sep = next((s for s in itertools.combinations(rest, k)
                        if nx.is_d_separator(g, {x}, {y}, set(s))), None)
            if sep is not None:
                rows.append({"x": x, "y": y, "given": list(sep)})
                break
    return pd.DataFrame(rows)


def prepare_dag_frame(df: pd.DataFrame) -> pd.DataFrame:
    """The DAG's observed nodes as numeric columns, complete cases only."""
    issue = pd.to_datetime(df["issue_d"], format="%b-%Y", errors="coerce")
    first_line = pd.to_datetime(df["earliest_cr_line"], format="%b-%Y", errors="coerce")
    out = pd.DataFrame({
        "emp_length": emp_length_to_years(df["emp_length"]),
        "annual_inc": df["annual_inc"],
        "dti": df["dti"],
        "earliest_cr_line_age": (issue - first_line).dt.days / 365.25,
        "fico_range_low": df["fico_range_low"],
        "inq_last_6mths": df["inq_last_6mths"],
        "default": df["target"].astype(float),
    })
    return out.dropna()


def residualize(v: np.ndarray, z: np.ndarray | None) -> np.ndarray:
    """What is left of `v` after a linear fit on `z` (just centering when z is None)."""
    if z is None or z.shape[1] == 0:
        return v - v.mean()
    design = np.column_stack([np.ones(len(z)), z])
    coef, *_ = np.linalg.lstsq(design, v, rcond=None)
    return v - design @ coef


def partial_corr(x: np.ndarray, y: np.ndarray, z: np.ndarray | None = None) -> float:
    rx, ry = residualize(x, z), residualize(y, z)
    return float(np.corrcoef(rx, ry)[0, 1])


def rank_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Rank-transform every column so the test is robust to skew and to the 0/1 outcome."""
    return frame.rank(method="average")


def bootstrap_partial_corr(ranked: pd.DataFrame, x: str, y: str, given: list[str],
                           n_boot: int, confidence: float, seed: int) -> tuple[float, float, float]:
    """Point estimate on the full frame and a percentile bootstrap interval."""
    xs, ys = ranked[x].to_numpy(), ranked[y].to_numpy()
    zs = ranked[given].to_numpy() if given else None
    point = partial_corr(xs, ys, zs)

    rng = np.random.default_rng(seed)
    n = len(ranked)
    draws = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        draws[b] = partial_corr(xs[idx], ys[idx], None if zs is None else zs[idx])
    alpha = (1 - confidence) / 2
    lo, hi = np.quantile(draws, [alpha, 1 - alpha])
    return point, float(lo), float(hi)


def verdict(lo: float, hi: float, band: float) -> str:
    """supported: interval inside the band. contradicted: interval clear of it."""
    if lo >= -band and hi <= band:
        return "supported"
    if lo > band or hi < -band:
        return "contradicted"
    return "inconclusive"


def run_placebo_tests(frame: pd.DataFrame, claims: pd.DataFrame, config: dict) -> pd.DataFrame:
    cfg = config["causal_dag_test"]
    ranked = rank_columns(frame)
    rows = []
    for claim in claims.itertuples():
        r, lo, hi = bootstrap_partial_corr(
            ranked, claim.x, claim.y, list(claim.given),
            cfg["n_bootstrap"], cfg["confidence"], cfg["seed"],
        )
        rows.append({
            "x": claim.x, "y": claim.y, "given": ", ".join(claim.given) or "(nothing)",
            "partial_r": r, "ci_low": lo, "ci_high": hi, "verdict": verdict(lo, hi, cfg["band"]),
        })
    return pd.DataFrame(rows)


def verdicts_at_bands(results: pd.DataFrame, bands: list[float]) -> pd.DataFrame:
    """Verdict counts under each tolerance band, from the same intervals."""
    rows = []
    for band in bands:
        v = results.apply(lambda r: verdict(r["ci_low"], r["ci_high"], band), axis=1)
        rows.append({"band": band, **{k: int((v == k).sum())
                                      for k in ("supported", "inconclusive", "contradicted")}})
    return pd.DataFrame(rows).set_index("band")


def residual_pair(frame: pd.DataFrame, x: str, y: str, given: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Rank residuals of x and y after conditioning, for plotting."""
    ranked = rank_columns(frame)
    z = ranked[given].to_numpy() if given else None
    return residualize(ranked[x].to_numpy(), z), residualize(ranked[y].to_numpy(), z)
