"""Charts for the deployment pipeline notebook (Notebook 12)."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from src.visualization.style import ABOVE, BELOW


def psi_plot(bins, figsize=(9, 4.5)):
    """Reference and new population share side by side, one pair of bars per bin."""
    x = np.arange(len(bins))
    w = 0.38
    fig, ax = plt.subplots(figsize=figsize)
    ax.bar(x - w / 2, bins["ref_pct"], width=w, color=BELOW, label="Reference (train)")
    ax.bar(x + w / 2, bins["new_pct"], width=w, color=ABOVE, label="New")
    ax.set_xticks(x)
    ax.set_xticklabels([f"bin {i + 1}" for i in range(len(bins))])
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_ylabel("Share of population")
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig, ax
