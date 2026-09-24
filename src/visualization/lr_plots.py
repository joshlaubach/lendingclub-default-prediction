"""Charts for the logistic regression notebook (Notebook 06)."""
import matplotlib.pyplot as plt
import numpy as np

from src.visualization.style import ABOVE, BELOW, NEUTRAL, add_reference_line


def coefficient_plot(table, figsize=(10, 9)):
    """Coefficient of each feature, largest at the top. Positive coefficients are drawn in red."""
    t = table.iloc[::-1]
    colors = [ABOVE if wrong else NEUTRAL for wrong in t["wrong_sign"]]
    fig, ax = plt.subplots(figsize=figsize)
    ax.barh(np.arange(len(t)), t["coefficient"], color=colors)
    add_reference_line(ax, 0, axis="x")
    ax.set_yticks(np.arange(len(t)))
    ax.set_yticklabels(t.index)
    ax.set_xlabel("Coefficient on the log-odds of default (negative is the expected sign)")
    fig.tight_layout()
    return fig, ax


def regularization_path_plot(grid, title=None, figsize=(12, 5.5)):
    """Train (dashed) and validation (solid) AUC against C, one panel per penalty.

    `title` is drawn as a figure-level title. It is set before `tight_layout` reserves
    space for it, so passing it here (rather than calling `fig.suptitle` afterward) is
    what keeps it from overlapping the panel titles.
    """
    ratios = sorted(grid["l1_ratio"].unique())
    fig, axes = plt.subplots(1, len(ratios), figsize=figsize, sharey=True)
    axes = np.atleast_1d(axes)
    for ax, ratio in zip(axes, ratios):
        g = grid[grid["l1_ratio"] == ratio].sort_values("C")
        ax.plot(g["C"], g["train_auc"], marker="o", markersize=4, linewidth=1.6, linestyle="--", color=BELOW, label="Train")
        ax.plot(g["C"], g["val_auc"], marker="o", markersize=4, linewidth=1.6, color=ABOVE, label="Validation")
        best = g.loc[g["val_auc"].idxmax()]
        ax.scatter([best["C"]], [best["val_auc"]], s=90, facecolors="none", edgecolors="black", zorder=3)
        ax.set_xscale("log")
        ax.set_title("L2 penalty" if ratio == 0 else "L1 penalty", fontsize=12)
        ax.set_xlabel("C (smaller is stronger regularization)")
    axes[0].set_ylabel("AUC")
    axes[0].legend(frameon=False)
    if title:
        fig.suptitle(title, x=0.01, ha="left")
        fig.tight_layout(rect=[0, 0, 1, 0.92])
    else:
        fig.tight_layout()
    return fig, axes
