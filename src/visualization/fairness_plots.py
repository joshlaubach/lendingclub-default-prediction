"""Charts for the fairness audit (Notebook 09)."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from src.visualization.style import ABOVE, BELOW, QUALITATIVE, add_reference_line


def air_plot(summary, threshold=0.80, figsize=(9, 4)):
    """Adverse impact ratio by group with a bootstrap interval, smallest at the top.

    A flagged group (below `threshold`) is drawn in red, otherwise blue.
    """
    s = summary.sort_values("adverse_impact_ratio")
    y = np.arange(len(s))
    colors = [ABOVE if flagged else BELOW for flagged in s["flagged"]]
    fig, ax = plt.subplots(figsize=figsize)
    ax.errorbar(
        s["adverse_impact_ratio"], y,
        xerr=[s["adverse_impact_ratio"] - s["adverse_impact_ratio_ci_low"],
              s["adverse_impact_ratio_ci_high"] - s["adverse_impact_ratio"]],
        fmt="none", ecolor="#999999", capsize=3, linewidth=1.4, zorder=1,
    )
    ax.scatter(s["adverse_impact_ratio"], y, color=colors, s=60, zorder=2)
    add_reference_line(ax, threshold, axis="x")
    ax.set_yticks(y)
    ax.set_yticklabels(s["group"])
    ax.set_xlabel("Adverse impact ratio (approval rate relative to the highest-approved group)")
    fig.tight_layout()
    return fig, ax


def rate_curve_plot(curve, panels: dict[str, list[str]], threshold=0.80, figsize=(13, 5)):
    """Adverse impact ratio across approval rates, one panel per grouping.

    Each group gets its own color and a shaded bootstrap band. `panels` maps a panel title to
    the list of group names to draw in it, e.g. {"By region": [...], "By home ownership": [...]}.
    """
    fig, axes = plt.subplots(1, len(panels), figsize=figsize, sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (title, groups) in zip(axes, panels.items()):
        for color, g in zip(QUALITATIVE, groups):
            gdf = curve[curve["group"] == g].sort_values("approval_rate_target")
            ax.plot(gdf["approval_rate_target"], gdf["adverse_impact_ratio"], color=color, linewidth=1.8, label=g)
            ax.fill_between(
                gdf["approval_rate_target"], gdf["adverse_impact_ratio_ci_low"], gdf["adverse_impact_ratio_ci_high"],
                color=color, alpha=0.18, linewidth=0,
            )
        add_reference_line(ax, threshold, axis="y")
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("Approval rate")
        ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.legend(frameon=False, fontsize=9)
    axes[0].set_ylabel("Adverse impact ratio")
    fig.tight_layout()
    return fig, axes
