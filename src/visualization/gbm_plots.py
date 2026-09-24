"""Charts for the LightGBM notebook (Notebook 07)."""
import matplotlib.pyplot as plt
import numpy as np

from src.visualization.style import ABOVE, BELOW, NEUTRAL, add_reference_line


def tuning_path_plot(grid, title=None, figsize=(15, 5)):
    """Validation AUC against tree depth, one line per learning rate, one panel per leaf size.

    The best setting overall is circled. `title` is drawn as a figure-level title, set
    before `tight_layout` reserves space for it so it does not overlap the panel titles.
    """
    leaf_sizes = sorted(grid["min_child_samples"].unique())
    rates = sorted(grid["learning_rate"].unique())
    colors = [BELOW, NEUTRAL, ABOVE]
    best = grid.loc[grid["val_auc"].idxmax()]
    fig, axes = plt.subplots(1, len(leaf_sizes), figsize=figsize, sharey=True)
    axes = np.atleast_1d(axes)
    for ax, leaf in zip(axes, leaf_sizes):
        for rate, color in zip(rates, colors):
            g = grid[(grid["min_child_samples"] == leaf) & (grid["learning_rate"] == rate)].sort_values("max_depth")
            ax.plot(g["max_depth"], g["val_auc"], marker="o", markersize=4, linewidth=1.6, color=color, label=f"learning rate {rate:g}")
        if best["min_child_samples"] == leaf:
            ax.scatter([best["max_depth"]], [best["val_auc"]], s=90, facecolors="none", edgecolors="black", zorder=3)
        ax.set_title(f"At least {leaf:,} loans per leaf", fontsize=12)
        ax.set_xlabel("Maximum tree depth")
        ax.set_xticks(sorted(grid["max_depth"].unique()))
    axes[0].set_ylabel("Validation AUC")
    axes[0].legend(frameon=False)
    if title:
        fig.suptitle(title, x=0.01, ha="left")
        fig.tight_layout(rect=[0, 0, 1, 0.90])
    else:
        fig.tight_layout()
    return fig, axes


def training_curve_plot(curve, best_iteration, max_trees, figsize=(11, 5.5)):
    """Validation AUC after each tree, with the tree count early stopping chose."""
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(curve["tree"], curve["val_auc"], linewidth=1.6, color=BELOW)
    add_reference_line(ax, best_iteration, axis="x")
    ax.annotate(f"chosen: {best_iteration} trees", (best_iteration, ax.get_ylim()[0]), xytext=(6, 8),
                textcoords="offset points", fontsize=10)
    ax.set_xlim(0, max_trees)
    ax.set_xlabel(f"Number of trees (limit {max_trees:,})")
    ax.set_ylabel("Validation AUC")
    fig.tight_layout()
    return fig, ax


def importance_plot(table, top_n=20, figsize=(10, 7)):
    """Share of total gain for the `top_n` features, largest at the top."""
    t = table.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=figsize)
    ax.barh(np.arange(len(t)), t["gain_share"], color=NEUTRAL)
    ax.set_yticks(np.arange(len(t)))
    ax.set_yticklabels(t.index)
    ax.xaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Share of total gain")
    fig.tight_layout()
    return fig, ax
