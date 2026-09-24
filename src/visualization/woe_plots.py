"""Charts for the WOE binning notebook (Notebook 05)."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from src.visualization.style import ABOVE, BELOW, NEUTRAL, REFERENCE, add_reference_line


def iv_plot(summary, threshold, figsize=(11, 6)):
    """Information value of each variable with its bootstrap interval, largest at the top."""
    s = summary.sort_values("iv")
    y = np.arange(len(s))
    fig, ax = plt.subplots(figsize=figsize)
    ax.errorbar(s["iv"], y, xerr=[s["iv"] - s["ci_low"], s["ci_high"] - s["iv"]],
                fmt="o", color=BELOW, capsize=3, linewidth=1.4)
    add_reference_line(ax, threshold, axis="x")
    ax.set_yticks(y)
    ax.set_yticklabels(s.index)
    ax.set_xlabel("Information value")
    fig.tight_layout()
    return fig, ax


def resolution_plot(tables, overall_rate, figsize=(13, 6)):
    """Default rate by DTI bin under several bin counts, drawn on the same axes."""
    fig, ax = plt.subplots(figsize=figsize)
    colors = [BELOW, ABOVE, NEUTRAL]
    for (label, t), color in zip(tables.items(), colors):
        ax.plot(t["mean_value"], t["default_rate"], marker="o", markersize=4, linewidth=1.6, color=color, label=label)
    add_reference_line(ax, overall_rate, axis="y")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Debt-to-income ratio (percentage points)")
    ax.set_ylabel("Default rate in the bin")
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig, ax


def covariate_panels(cov, labels, figsize=(13, 8)):
    """Average of each control across DTI bins, one panel per control."""
    fig, axes = plt.subplots(2, 2, figsize=figsize, sharex=True)
    for ax, (col, label) in zip(axes.ravel(), labels.items()):
        ax.plot(cov["dti"], cov[col], marker="o", markersize=4, linewidth=1.6, color=NEUTRAL)
        ax.set_title(label, fontsize=12)
    for ax in axes[1]:
        ax.set_xlabel("Debt-to-income ratio (percentage points)")
    fig.tight_layout()
    return fig, axes


def residual_plot(raw, residual_tables, figsize=(14, 6)):
    """WOE across raw DTI (left) and across DTI after removing what the controls explain (right)."""
    fig, (left, right) = plt.subplots(1, 2, figsize=figsize, sharey=True)
    left.plot(raw["mean_value"], raw["woe"], marker="o", markersize=4, linewidth=1.6, color=NEUTRAL)
    left.set_title("Raw DTI", fontsize=12)
    left.set_xlabel("Debt-to-income ratio (percentage points)")
    left.set_ylabel("Weight of evidence (higher is lower risk)")
    for (label, t), color in zip(residual_tables.items(), [BELOW, ABOVE]):
        right.plot(t["mean_value"], t["woe"], marker="o", markersize=4, linewidth=1.6, color=color, label=label)
    right.set_title("DTI after removing what the controls explain", fontsize=12)
    right.set_xlabel("DTI minus expected DTI (percentage points)")
    right.legend(frameon=False)
    for ax in (left, right):
        add_reference_line(ax, 0, axis="y")
    fig.tight_layout()
    return fig, (left, right)


def replication_plot(pairs, figsize=(14, 8)):
    """WOE by bin in training and validation, one panel per variable.

    `pairs` maps a title to (train table, validation table), both on the training bins.
    """
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    for ax, (title, (train_t, val_t)) in zip(axes.ravel(), pairs.items()):
        ax.plot(train_t["mean_value"], train_t["woe"], marker="o", markersize=4, linewidth=1.6, color=BELOW, label="Training (2007-2014)")
        ax.plot(val_t["mean_value"], val_t["woe"], marker="s", markersize=4, linewidth=1.6, color=ABOVE, label="Validation (2015)")
        add_reference_line(ax, 0, axis="y")
        ax.set_title(title, fontsize=12)
    axes[0, 0].legend(frameon=False)
    fig.tight_layout()
    return fig, axes


def settings_plot(gains, baseline, figsize=(11, 5)):
    """Validation AUC gain of each binning setting over the baseline, with its interval."""
    g = gains.drop(index=baseline)
    y = np.arange(len(g))
    fig, ax = plt.subplots(figsize=figsize)
    ax.errorbar(g["auc_gain"], y, xerr=[g["auc_gain"] - g["ci_low"], g["ci_high"] - g["auc_gain"]],
                fmt="o", color=BELOW, capsize=4, linewidth=1.6)
    add_reference_line(ax, 0, axis="x")
    ax.set_yticks(y)
    ax.set_yticklabels(g.index)
    ax.set_xlabel(f"Validation AUC minus that of the baseline ({baseline})")
    fig.tight_layout()
    return fig, ax
