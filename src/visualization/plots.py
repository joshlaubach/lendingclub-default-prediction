"""Reusable chart functions for the EDA notebook."""
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.ticker import StrMethodFormatter

from src.visualization.style import (
    ABOVE,
    DIVERGING_CMAP,
    NEUTRAL,
    OUTCOME_LABELS,
    OUTCOME_PALETTE,
    REFERENCE,
    add_reference_line,
    side_color,
)


def bar_chart(ax, categories, values, *, text=None, horizontal=False, tick_fmt="{x:,.0f}",
              reference=None, title=None, xlabel=None, ylabel=None):
    """Bar chart with a value label on every bar.

    With `reference`, bars are colored above/below it and a dashed line is drawn;
    otherwise they are neutral. `text` overrides the default value labels.
    """
    categories, values = list(categories), np.asarray(values, dtype=float)
    colors = [NEUTRAL] * len(values) if reference is None else [side_color(v, reference) for v in values]
    text = text or [tick_fmt.format(x=v) for v in values]
    pad = values.max() * 0.015

    if horizontal:
        ax.barh(categories, values, color=colors)
        ax.invert_yaxis()
        ax.set_xlim(0, values.max() * 1.18)
        ax.xaxis.set_major_formatter(StrMethodFormatter(tick_fmt))
        for i, (v, label) in enumerate(zip(values, text)):
            ax.text(v + pad, i, label, va="center", fontsize=9)
    else:
        ax.bar(categories, values, color=colors)
        ax.set_ylim(0, values.max() * 1.15)
        ax.yaxis.set_major_formatter(StrMethodFormatter(tick_fmt))
        for i, (v, label) in enumerate(zip(values, text)):
            ax.text(i, v + pad, label, ha="center", va="bottom", fontsize=9)

    if reference is not None:
        add_reference_line(ax, reference, axis="x" if horizontal else "y")
    if title:
        ax.set_title(title)
    ax.set_xlabel(xlabel or "")
    ax.set_ylabel(ylabel or "")


def outcome_histogram(df, x, *, xlabel, title, xtick_fmt=None, bins=20, figsize=(13, 6)):
    """Side-by-side histogram of `x` for Fully Paid vs Charged Off loans (needs `is_default`)."""
    data = df.assign(**{"Loan outcome": df["is_default"].map(OUTCOME_LABELS)})
    fig, ax = plt.subplots(figsize=figsize)
    sns.histplot(data=data, x=x, hue="Loan outcome", hue_order=list(OUTCOME_PALETTE), bins=bins,
                 multiple="dodge", alpha=0.7, palette=OUTCOME_PALETTE, edgecolor="white",
                 linewidth=0.25, ax=ax)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Loan count")
    ax.set_title(title)
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    if xtick_fmt:
        ax.xaxis.set_major_formatter(StrMethodFormatter(xtick_fmt))
    fig.tight_layout()
    return fig, ax


def vintage_chart(summary, figsize=(13, 6)):
    """Resolved loan counts (bars) and default rate (line) by origination year."""
    years = summary.index.astype(int).astype(str)
    fig, ax = plt.subplots(figsize=figsize)
    ax.bar(years, summary["n_resolved"], color=NEUTRAL, alpha=0.7)
    ax.set_xlabel("Issue year")
    ax.set_ylabel("Resolved loans")
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax2 = ax.twinx()
    ax2.spines["right"].set_visible(True)
    ax2.plot(years, summary["default_rate_resolved (%)"], color=ABOVE, marker="o")
    ax2.set_ylabel("Default rate (%)")
    ax2.yaxis.set_major_formatter(StrMethodFormatter("{x:.0f}%"))
    ax.set_title("Resolved Loans (bars) and Default Rate (line) by Origination Year")
    fig.tight_layout()
    return fig, ax


def monthly_rate_chart(monthly, marks=None, figsize=(13, 6)):
    """Default rate (line) and loan count (bars) by issue month.

    `marks` maps a label to an issue month; each gets a dashed vertical line.
    """
    fig, ax = plt.subplots(figsize=figsize)
    ax.bar(monthly.index, monthly["n_loans"], width=22, color=NEUTRAL, alpha=0.35)
    ax.set_ylabel("Labeled loans")
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax2 = ax.twinx()
    ax2.spines["right"].set_visible(True)
    ax2.plot(monthly.index, monthly["default_rate"] * 100, color=ABOVE, marker="o", markersize=3)
    ax2.set_ylabel("24-month default rate (%)")
    ax2.yaxis.set_major_formatter(StrMethodFormatter("{x:.0f}%"))
    top = ax2.get_ylim()[1]
    span = top - ax2.get_ylim()[0]
    for i, (label, month) in enumerate((marks or {}).items()):
        ax2.axvline(month, color=REFERENCE, linestyle="--", linewidth=1)
        ax2.text(month, top - span * 0.04 * (i + 1), f" {label}", va="top", fontsize=9, color=REFERENCE)
    ax.set_xlabel("Issue month")
    fig.tight_layout()
    return fig, ax


def correlation_heatmap(corr, title, figsize=(9, 7)):
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(corr, annot=True, fmt=".2f", cmap=DIVERGING_CMAP, center=0, vmin=-1, vmax=1,
                square=True, ax=ax)
    ax.set_title(title, pad=15)
    fig.tight_layout()
    return fig, ax
