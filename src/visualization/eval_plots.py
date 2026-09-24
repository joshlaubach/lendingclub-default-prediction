"""Charts for the evaluation notebook (Notebook 08)."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from src.visualization.style import ABOVE, BELOW, NEUTRAL, REFERENCE, add_reference_line

MODEL_COLORS = {"logistic_regression": BELOW, "lightgbm": ABOVE}


def roc_plot(curves: dict[str, tuple], auc: dict[str, float], figsize=(6.5, 6.5)):
    """ROC curve for each model, with its AUC in the legend."""
    fig, ax = plt.subplots(figsize=figsize)
    for name, (fpr, tpr) in curves.items():
        ax.plot(fpr, tpr, linewidth=1.8, color=MODEL_COLORS.get(name, NEUTRAL), label=f"{name} (AUC={auc[name]:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color=REFERENCE, linewidth=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig, ax


def calibration_plot(summaries: dict[str, "pd.DataFrame"], figsize=(6.5, 6.5)):
    """Observed against predicted default rate per bucket, with a bootstrap interval, one line per model."""
    fig, ax = plt.subplots(figsize=figsize)
    top = 0
    for name, s in summaries.items():
        color = MODEL_COLORS.get(name, NEUTRAL)
        ax.errorbar(s["predicted_rate"], s["observed_rate"],
                     yerr=[s["observed_rate"] - s["observed_low"], s["observed_high"] - s["observed_rate"]],
                     fmt="o-", markersize=4, linewidth=1.6, capsize=3, color=color, label=name)
        top = max(top, s["predicted_rate"].max(), s["observed_rate"].max())
    ax.plot([0, top], [0, top], linestyle="--", color=REFERENCE, linewidth=1, label="perfect calibration")
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Predicted default rate (bucket mean)")
    ax.set_ylabel("Observed default rate (bucket mean)")
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig, ax


def paired_gap_plot(gaps, figsize=(8, 4)):
    """GBM-minus-LR estimate and interval for each metric, one row per metric."""
    y = np.arange(len(gaps))
    fig, ax = plt.subplots(figsize=figsize)
    ax.errorbar(gaps["estimate"], y, xerr=[gaps["estimate"] - gaps["ci_low"], gaps["ci_high"] - gaps["estimate"]],
                fmt="o", color=BELOW, capsize=4, linewidth=1.6, markersize=6)
    add_reference_line(ax, 0, axis="x")
    ax.set_yticks(y)
    ax.set_yticklabels(gaps["metric"].str.upper())
    ax.set_xlabel("LightGBM minus logistic regression (bootstrap interval)")
    fig.tight_layout()
    return fig, ax


def stability_plot(summary, figsize=(8, 4.5)):
    """Validation and test AUC with their intervals, one row per model."""
    models = summary["model"].unique()
    y = np.arange(len(models))
    fig, ax = plt.subplots(figsize=figsize)
    for offset, split, color in [(0.12, "validation", NEUTRAL), (-0.12, "test", ABOVE)]:
        s = summary[summary["split"] == split].set_index("model").loc[models]
        ax.errorbar(s["estimate"], y + offset, xerr=[s["estimate"] - s["ci_low"], s["ci_high"] - s["estimate"]],
                     fmt="o", color=color, capsize=4, linewidth=1.6, markersize=6, label=split)
    ax.set_yticks(y)
    ax.set_yticklabels(models)
    ax.set_xlabel("AUC")
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig, ax
