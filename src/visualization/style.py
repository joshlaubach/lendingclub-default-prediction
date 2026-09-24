"""Shared plotting style: palette, matplotlib defaults, and small helpers.

Color carries one meaning across the project: brick red is above the overall
default rate, steel blue is below it, slate is neutral.
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

ABOVE = "#B4472F"
BELOW = "#4A7BA6"
NEUTRAL = "#6B7A8C"
REFERENCE = "#7F7F7F"

DIVERGING_CMAP = LinearSegmentedColormap.from_list("below_above", [BELOW, "#E3DED3", ABOVE])

OUTCOME_LABELS = {0: "Fully Paid", 1: "Charged Off"}
OUTCOME_PALETTE = {"Fully Paid": BELOW, "Charged Off": ABOVE}

# For distinguishing several named categories on one plot (e.g. one line per region), where
# no category is "above" or "below" a reference. Not for a value-vs-reference plot -- use
# ABOVE/BELOW/NEUTRAL for that. Color-blind-safe (Okabe-Ito), reusing BELOW/ABOVE/NEUTRAL first.
QUALITATIVE = [BELOW, ABOVE, NEUTRAL, "#C9A227", "#3E7C59", "#7D5BA6"]

# Categories with fewer loans than this are flagged as thin (hollow, hatched or dropped).
MIN_LOANS = 1000


def set_style():
    plt.rcParams.update({
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 12,
        "axes.labelsize": 11,
        "figure.titlesize": 16,
        "figure.titleweight": "bold",
    })


def side_color(value, reference):
    return ABOVE if value > reference else BELOW


def add_reference_line(ax, value, axis="x"):
    line = ax.axvline if axis == "x" else ax.axhline
    line(value, color=REFERENCE, linestyle="--", linewidth=1, zorder=1)


def save_figure(fig, filename):
    fig.savefig(FIGURES_DIR / filename, dpi=150, bbox_inches="tight")
