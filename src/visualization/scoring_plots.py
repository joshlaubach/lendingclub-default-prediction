"""Charts for the open-book scoring notebook (Notebook 11)."""
import matplotlib.pyplot as plt
import numpy as np

from src.visualization.style import ABOVE, BELOW, NEUTRAL, add_reference_line


def pd_distribution_plot(predicted_pd, tier_boundaries, figsize=(9, 4.5)):
    """Predicted-PD histogram over the unresolved book, with the risk-tier boundaries marked."""
    fig, ax = plt.subplots(figsize=figsize)
    ax.hist(predicted_pd, bins=50, color=NEUTRAL)
    for b in tier_boundaries[1:-1]:
        add_reference_line(ax, b, axis="x")
    ax.set_xlabel("Predicted PD")
    ax.set_ylabel("Loan count")
    fig.tight_layout()
    return fig, ax


def cohort_plot(cohort_summary, figsize=(8, 4.5)):
    """Mean predicted PD by current loan status, highest first."""
    s = cohort_summary.sort_values("mean_predicted_pd")
    y = np.arange(len(s))
    fig, ax = plt.subplots(figsize=figsize)
    ax.barh(y, s["mean_predicted_pd"], color=NEUTRAL)
    ax.set_yticks(y)
    ax.set_yticklabels(s.index)
    ax.set_xlabel("Mean predicted PD")
    fig.tight_layout()
    return fig, ax


def elapsed_time_plot(by_month, figsize=(9, 4.5)):
    """Mean predicted PD by months elapsed since issue, to check for drift with recency
    that origination-time features should not produce."""
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(by_month.index, by_month["mean_predicted_pd"], marker="o", markersize=4, linewidth=1.6, color=BELOW)
    ax.set_xlabel("Months elapsed since issue")
    ax.set_ylabel("Mean predicted PD")
    fig.tight_layout()
    return fig, ax
