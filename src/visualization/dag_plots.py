"""Charts for the DAG placebo tests (Notebook 03)."""
import textwrap

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from src.causal.dag_tests import residual_pair
from src.visualization.style import ABOVE, BELOW, NEUTRAL, REFERENCE

VERDICT_COLORS = {"supported": BELOW, "inconclusive": NEUTRAL, "contradicted": ABOVE}

NODE_POSITIONS = {
    "emp_length": (0, 2),
    "annual_inc": (1, 2.6),
    "dti": (2, 2),
    "earliest_cr_line_age": (0, 0),
    "fico_range_low": (1, 0),
    "inq_last_6mths": (2, 1.35),
    "unobserved_credit_need": (3, 0.5),
    "default": (3, 1.5),
}


DISPLAY_NAMES = {
    "emp_length": "Employment length",
    "annual_inc": "Annual income",
    "dti": "Debt-to-income",
    "earliest_cr_line_age": "Credit history age",
    "fico_range_low": "FICO score",
    "inq_last_6mths": "Recent inquiries",
    "unobserved_credit_need": "Unobserved credit need",
    "default": "Default",
}

NODE_SIZE = 8000
NODE_LABEL_WIDTH = 11


def display_name(column):
    return DISPLAY_NAMES.get(column, column)


def claim_label(row):
    given = "" if row["given"] == "(nothing)" else " | " + ", ".join(display_name(c) for c in row["given"].split(", "))
    return f"{display_name(row['x'])} vs {display_name(row['y'])}{given}"


def forest_plot(results, band, figsize=(13, 7)):
    """Partial correlation and bootstrap interval for every claim, against the band."""
    res = results.assign(abs_r=results["partial_r"].abs()).sort_values("abs_r").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=figsize)
    ax.axvspan(-band, band, color=BELOW, alpha=0.12, zorder=0)
    ax.axvline(0, color=REFERENCE, linestyle="--", linewidth=1, zorder=1)
    for i, row in res.iterrows():
        color = VERDICT_COLORS[row["verdict"]]
        ax.plot([row["ci_low"], row["ci_high"]], [i, i], color=color, linewidth=2)
        ax.scatter(row["partial_r"], i, color=color, s=40, zorder=3)
    ax.set_yticks(range(len(res)))
    ax.set_yticklabels([claim_label(r) for _, r in res.iterrows()], fontsize=9)
    ax.set_xlabel("Rank partial correlation (95% bootstrap interval)")
    ax.text(band, len(res) - 0.4, f" band ±{band}", color=BELOW, fontsize=9, va="bottom")
    handles = [plt.Line2D([0], [0], color=c, marker="o", linewidth=2, label=k)
               for k, c in VERDICT_COLORS.items()]
    ax.legend(handles=handles, loc="lower right", frameon=False)
    fig.tight_layout()
    return fig, ax


def residual_panels(frame, claims, n_bins=20, ncols=3, panel_size=(4.6, 3.8)):
    """Binned mean of y's residual across x's residual: a flat line means no leftover link.

    Residuals are rank residuals, shown as a share of the row count so the axes read 0-1.
    """
    n = len(frame)
    nrows = int(np.ceil(len(claims) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(panel_size[0] * ncols, panel_size[1] * nrows),
                             sharey=True, squeeze=False)
    for ax, (_, c) in zip(axes.flat, claims.iterrows()):
        rx, ry = residual_pair(frame, c["x"], c["y"], [g for g in c["given"].split(", ") if g != "(nothing)"])
        bins = pd.qcut(rx, n_bins, labels=False, duplicates="drop")
        g = pd.DataFrame({"rx": rx, "ry": ry, "bin": bins}).groupby("bin")
        mx, my, se = g["rx"].mean(), g["ry"].mean(), g["ry"].sem()
        ax.errorbar(mx / n, my / n, yerr=se / n, fmt="o", markersize=4, linewidth=1,
                    color=VERDICT_COLORS[c["verdict"]])
        ax.axhline(0, color=REFERENCE, linestyle="--", linewidth=1)
        ax.set_title(f"{display_name(c['x'])} vs {display_name(c['y'])}", fontsize=10)
        ax.set_xlabel(f"{display_name(c['x'])} residual", fontsize=9)
    for ax in axes.flat[len(claims):]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("mean outcome residual", fontsize=9)
    fig.tight_layout()
    return fig, axes


def dag_with_findings(g, results, figsize=(12, 7.5)):
    """Hypothesized edges in grey; contradicted pairs as dashed red lines with no direction."""
    fig, ax = plt.subplots(figsize=figsize)
    hypothesized = [(u, v) for u, v, d in g.edges(data=True) if not d["latent"]]
    latent = [(u, v) for u, v, d in g.edges(data=True) if d["latent"]]
    nx.draw_networkx_nodes(g, NODE_POSITIONS, ax=ax, node_color="#E3DED3", node_size=NODE_SIZE)
    labels = {n: textwrap.fill(display_name(n), NODE_LABEL_WIDTH) for n in g}
    nx.draw_networkx_labels(g, NODE_POSITIONS, labels=labels, ax=ax, font_size=9)
    nx.draw_networkx_edges(g, NODE_POSITIONS, edgelist=hypothesized, ax=ax, arrowsize=20, edge_color=NEUTRAL, node_size=NODE_SIZE)
    nx.draw_networkx_edges(g, NODE_POSITIONS, edgelist=latent, ax=ax, arrowsize=20, style="dotted",
                           edge_color=REFERENCE, node_size=NODE_SIZE)
    bad = results[results["verdict"] == "contradicted"]
    nx.draw_networkx_edges(g, NODE_POSITIONS, edgelist=list(zip(bad["x"], bad["y"])), ax=ax, arrows=False,
                           node_size=NODE_SIZE, style="dashed", edge_color=ABOVE, width=1.6)
    handles = [
        plt.Line2D([0], [0], color=NEUTRAL, label="hypothesized edge"),
        plt.Line2D([0], [0], color=REFERENCE, linestyle=":", label="unobserved confounder"),
        plt.Line2D([0], [0], color=ABOVE, linestyle="--", label="contradicted independence (direction unknown)"),
    ]
    ax.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.05))
    ax.margins(0.1)
    ax.axis("off")
    fig.tight_layout()
    return fig, ax
