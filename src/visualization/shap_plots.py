"""Charts for the SHAP explanations notebook (Notebook 10).

The SHAP summary (beeswarm) plots use `shap.summary_plot` directly, in the notebook, since
that is a standard third-party chart type this project did not invent. This module holds
the two charts built specifically for this notebook's checks.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from src.visualization.style import ABOVE, BELOW, NEUTRAL


def reason_frequency_plot(table, top_n=15, figsize=(10, 7)):
    """Share of loans (with a reason) where each feature is one of the reason codes."""
    t = table.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=figsize)
    ax.barh(np.arange(len(t)), t["share_of_loans_with_a_reason"], color=NEUTRAL)
    ax.set_yticks(np.arange(len(t)))
    ax.set_yticklabels(t.index)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Share of loans with a reason where this feature is one of them")
    fig.tight_layout()
    return fig, ax


def shap_comparison_plot(comparison, top_n=15, figsize=(10, 8)):
    """Mean |SHAP| share for the logistic regression and LightGBM, on shared raw columns."""
    t = comparison.head(top_n).iloc[::-1]
    y = np.arange(len(t))
    h = 0.36
    fig, ax = plt.subplots(figsize=figsize)
    ax.barh(y + h / 2, t["lr_share"], height=h, color=BELOW, label="Logistic regression")
    ax.barh(y - h / 2, t["gbm_share"], height=h, color=ABOVE, label="LightGBM")
    ax.set_yticks(y)
    ax.set_yticklabels(t.index)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Share of that model's total mean |SHAP|")
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig, ax
