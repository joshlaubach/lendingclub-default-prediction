"""Charts for the DTI effect analysis (Notebook 04)."""
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.ticker import FuncFormatter, PercentFormatter

from src.visualization.dag_plots import display_name
from src.visualization.style import ABOVE, BELOW, NEUTRAL, REFERENCE, add_reference_line

INCOME_FORMAT = FuncFormatter(lambda x, _: f"${x / 1000:,.0f}k")


def dose_response_plot(curves, figsize=(13, 6)):
    """Mean predicted default probability across DTI, one line per income level."""
    levels = sorted(curves["income"].unique())
    palette = sns.light_palette(BELOW, n_colors=len(levels) + 2)[2:]
    fig, ax = plt.subplots(figsize=figsize)
    sns.lineplot(
        data=curves.assign(income=curves["income"].map(lambda v: f"${v / 1000:,.0f}k")),
        x="dti", y="default_probability", hue="income", hue_order=[f"${v / 1000:,.0f}k" for v in levels],
        palette=palette, linewidth=2.2, ax=ax,
    )
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Debt-to-income ratio (percentage points)")
    ax.set_ylabel("Predicted 24-month default rate")
    ax.legend(title="Annual income", frameon=False)
    fig.tight_layout()
    return fig, ax


def effect_by_income_plot(summaries, metric="risk_difference", figsize=(13, 6), as_percent=True):
    """Effect of the DTI step at each income level, with intervals, for one or more samples.

    `summaries` maps a label to the output of `summarize_bootstrap`.
    """
    colors = [BELOW, ABOVE, NEUTRAL]
    fig, ax = plt.subplots(figsize=figsize)
    n = len(summaries)
    for i, (label, summ) in enumerate(summaries.items()):
        s = summ[summ["metric"] == metric].sort_values("income")
        scale = 100 if as_percent else 1
        x = np.arange(len(s)) + (i - (n - 1) / 2) * 0.18
        ax.errorbar(x, s["estimate"] * scale,
                    yerr=[(s["estimate"] - s["ci_low"]) * scale, (s["ci_high"] - s["estimate"]) * scale],
                    fmt="o", color=colors[i % len(colors)], capsize=4, linewidth=1.6, label=label)
    ax.set_xticks(range(len(s)))
    ax.set_xticklabels([f"${v / 1000:,.0f}k" for v in s["income"]])
    ax.set_xlabel("Annual income")
    ax.set_ylabel("Change in default rate (percentage points)" if as_percent else metric)
    if metric == "risk_difference":
        add_reference_line(ax, 0, axis="y")
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig, ax


def adjustment_sets_plot(primary_summary, variants, metric="risk_difference", figsize=(13, 6)):
    """Point estimates from other adjustment sets against the primary set's interval."""
    p = primary_summary[primary_summary["metric"] == metric].sort_values("income")
    x = np.arange(len(p))
    fig, ax = plt.subplots(figsize=figsize)
    ax.fill_between(x, p["ci_low"] * 100, p["ci_high"] * 100, color=BELOW, alpha=0.18,
                    label="Primary set, 95% interval")
    ax.plot(x, p["estimate"] * 100, color=BELOW, linewidth=2, marker="o", label="Primary set")
    marks = ["s", "^", "D"]
    for i, (label, est) in enumerate(variants.items()):
        ax.plot(x, est.loc[p["income"], metric].to_numpy() * 100, linestyle="--", marker=marks[i % 3],
                color=[ABOVE, NEUTRAL, REFERENCE][i % 3], label=label)
    ax.set_xticks(x)
    ax.set_xticklabels([f"${v / 1000:,.0f}k" for v in p["income"]])
    ax.set_xlabel("Annual income")
    ax.set_ylabel("Change in default rate (percentage points)")
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig, ax


def balance_plot(smd, threshold=0.1, figsize=(11, 5)):
    """Standardized mean differences before and after matching."""
    order = smd["before"].abs().sort_values().index
    fig, ax = plt.subplots(figsize=figsize)
    y = np.arange(len(order))
    ax.scatter(smd.loc[order, "before"], y, color=ABOVE, label="Before matching", zorder=3)
    ax.scatter(smd.loc[order, "after"], y, color=BELOW, label="After matching", zorder=3)
    for v in (-threshold, threshold):
        add_reference_line(ax, v)
    add_reference_line(ax, 0)
    ax.set_yticks(y)
    ax.set_yticklabels([display_name(c) for c in order])
    ax.set_xlabel("Standardized mean difference (high DTI minus low DTI)")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    return fig, ax


def spline_plot(curves, figsize=(14, 6)):
    """Fitted log-odds across DTI (left) and its slope (right), with 95% bands, one color per income."""
    levels = sorted(curves["income"].unique())
    palette = sns.light_palette(BELOW, n_colors=len(levels) + 2)[2:]
    fig, (ax_level, ax_slope) = plt.subplots(1, 2, figsize=figsize)
    for color, income in zip(palette, levels):
        c = curves[curves["income"] == income]
        label = f"${income / 1000:,.0f}k"
        ax_level.plot(c["dti"], c["log_odds"], color=color, linewidth=2.2, label=label)
        ax_level.fill_between(c["dti"], c["log_odds_low"], c["log_odds_high"], color=color, alpha=0.2)
        ax_slope.plot(c["dti"], c["slope"], color=color, linewidth=2.2, label=label)
        ax_slope.fill_between(c["dti"], c["slope_low"], c["slope_high"], color=color, alpha=0.2)
    add_reference_line(ax_slope, 0, axis="y")
    ax_level.set_title("Fitted Log-Odds of Default")
    ax_level.set_ylabel("Log-odds of default (other factors at their averages)")
    ax_slope.set_title("Slope: Added Log-Odds per Extra DTI Point")
    ax_slope.set_ylabel("Change in log-odds per DTI point")
    for ax in (ax_level, ax_slope):
        ax.set_xlabel("Debt-to-income ratio (percentage points)")
    ax_level.legend(title="Annual income", frameon=False)
    fig.tight_layout()
    return fig, (ax_level, ax_slope)
