"""Default-rate panels for the categorical features (EDA section 5.6).

Every panel function takes (ax, t, overall): `t` is the slice of the summary from
`build_category_summary` for one feature, `overall` is the overall default rate (0-1).
"""
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.ticker import StrMethodFormatter

from src.visualization.style import (
    ABOVE,
    DIVERGING_CMAP,
    MIN_LOANS,
    NEUTRAL,
    PROJECT_ROOT,
    REFERENCE,
    add_reference_line,
    side_color,
)

CATEGORICAL_COLUMNS = ["term", "home_ownership", "verification_status", "purpose", "emp_length", "addr_state"]
EMP_ORDER = ["< 1 year", "1 year"] + [f"{i} years" for i in range(2, 10)] + ["10+ years", "Not reported"]
EMP_TICKS = ["<1"] + [str(i) for i in range(1, 10)] + ["10+"]
LABEL_BOX = {"facecolor": "white", "edgecolor": "none", "pad": 1}
STATES_SHAPEFILE = PROJECT_ROOT / "data" / "external" / "us_states" / "cb_2022_us_state_20m.shp"


def build_category_summary(res, columns=CATEGORICAL_COLUMNS):
    """Count, default rate and share of loans per category (res needs `is_default`)."""
    tables = []
    for col in columns:
        t = res.groupby(col, observed=True, dropna=False)["is_default"].agg(["size", "mean"])
        t.columns = ["count", "default_rate"]
        t["share"] = t["count"] / t["count"].sum()
        t = t.reset_index().rename(columns={col: "category"})
        t.insert(0, "feature", col)
        t["category"] = t["category"].astype(object).fillna("Not reported").astype(str).str.strip()
        tables.append(t)
    return pd.concat(tables, ignore_index=True)


def _ci_halfwidth(rate, n):
    """95% normal-approximation half-width for a proportion."""
    return 1.96 * np.sqrt(rate * (1 - rate) / n)


def _pretty(labels):
    return labels.str.replace("_", " ").str.title()


def plot_term(ax, t, overall):
    """Variable-width bars: height is the default rate, width is the share of loans."""
    t = t.sort_values("category")
    rates = t["default_rate"].to_numpy() * 100
    gap = 0.04
    widths = t["share"].to_numpy() * (1 - gap * (len(t) - 1))
    lefts = np.concatenate([[0], np.cumsum(widths[:-1] + gap)])

    ax.bar(lefts, rates, width=widths, align="edge", color=[side_color(r, overall * 100) for r in rates])
    for left, width, rate, share, n in zip(lefts, widths, rates, t["share"], t["count"]):
        ax.text(left + width / 2, rate + 0.6, f"{rate:.1f}%", ha="center", va="bottom", fontsize=14, fontweight="bold")
        ax.text(left + width / 2, rate / 2, f"{share:.0%} of loans\n(n={n:,})", ha="center", va="center",
                color="white", fontsize=9)
    add_reference_line(ax, overall * 100, axis="y")
    ax.set_xticks(lefts + widths / 2, t["category"])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(0, lefts[-1] + widths[-1])
    ax.set_ylim(0, rates.max() * 1.15)
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.0f}%"))
    ax.set_ylabel("Default rate (%)")
    ax.set_xlabel("Bar width = share of loans")


def plot_home_ownership(ax, t, overall, min_loans=MIN_LOANS):
    """Horizontal bars; categories under `min_loans` are dropped and footnoted."""
    kept = t[t["count"] >= min_loans].sort_values("default_rate", ascending=False)
    dropped = t[t["count"] < min_loans]
    rates = kept["default_rate"].to_numpy() * 100

    ax.barh(np.arange(len(kept)), rates, color=[side_color(r, overall * 100) for r in rates])
    for i, (rate, share) in enumerate(zip(rates, kept["share"])):
        ax.text(rate + 0.4, i, f"{rate:.1f}%  ·  {share:.0%} of loans", va="center", fontsize=9, bbox=LABEL_BOX)
    add_reference_line(ax, overall * 100)
    ax.set_yticks(np.arange(len(kept)), _pretty(kept["category"]))
    ax.invert_yaxis()
    ax.set_xlim(0, rates.max() * 1.6)
    ax.set_xlabel("Default rate (%)")
    if len(dropped):
        names = ", ".join(dropped["category"])
        ax.text(0, -0.22, f"Excludes {names} ({dropped['count'].sum():,} loans, {dropped['share'].sum():.2%})",
                transform=ax.transAxes, fontsize=8, color=REFERENCE)


def plot_verification(ax, t, overall):
    """Dot plot of each category's gap from the overall default rate, in percentage points."""
    t = t.sort_values("default_rate", ascending=False)
    rates = t["default_rate"].to_numpy() * 100
    gaps = rates - overall * 100
    y = np.arange(len(t))
    colors = [side_color(r, overall * 100) for r in rates]

    ax.hlines(y, 0, gaps, color=colors, linewidth=3)
    ax.scatter(gaps, y, s=180, color=colors, zorder=3)
    for yi, gap, rate in zip(y, gaps, rates):
        ax.text(gap + np.sign(gap) * 0.9, yi, f"{gap:+.1f} pp ({rate:.1f}%)", va="center",
                ha="left" if gap > 0 else "right", fontsize=9)
    add_reference_line(ax, 0)
    ax.set_yticks(y, [f"{c}\n(n={n:,})" for c, n in zip(_pretty(t["category"]), t["count"])])
    ax.invert_yaxis()
    lim = np.abs(gaps).max() * 2.7
    ax.set_xlim(-lim, lim)
    ax.set_xlabel(f"Percentage points vs. overall rate ({overall:.1%})")


def plot_purpose(ax, t, overall, min_loans=MIN_LOANS):
    """Ranked lollipop chart; hollow markers flag categories under `min_loans`."""
    t = t.sort_values("default_rate", ascending=False)
    rates = t["default_rate"].to_numpy() * 100
    thin = (t["count"] < min_loans).to_numpy()
    colors = np.array([side_color(r, overall * 100) for r in rates])
    y = np.arange(len(t))

    ax.hlines(y, 0, rates, color=colors, linewidth=2)
    ax.scatter(rates[~thin], y[~thin], s=70, color=colors[~thin], zorder=3)
    ax.scatter(rates[thin], y[thin], s=70, facecolors="white", edgecolors=colors[thin], linewidths=2, zorder=3)
    for yi, rate in zip(y, rates):
        ax.text(rate + 0.6, yi, f"{rate:.1f}%", va="center", fontsize=9, bbox=LABEL_BOX)
    add_reference_line(ax, overall * 100)

    labels = [f"{c} (n={n:,})" if is_thin else c for c, n, is_thin in zip(_pretty(t["category"]), t["count"], thin)]
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, rates.max() * 1.15)
    ax.set_xlabel("Default rate (%)")
    if thin.any():
        ax.text(0, -0.15, f"Hollow marker: fewer than {min_loans:,} loans", transform=ax.transAxes,
                fontsize=8, color=REFERENCE)


def plot_emp_length(ax, t, overall):
    """Default rate by tenure with 95% CIs; missing tenure is set apart on the right."""
    t = t.set_index("category").reindex(EMP_ORDER)
    reported, missing = t.iloc[:-1], t.iloc[-1]
    x = np.arange(len(reported))
    x_missing = len(reported) + 1
    rates = reported["default_rate"].to_numpy() * 100
    errs = _ci_halfwidth(reported["default_rate"], reported["count"]).to_numpy() * 100
    m_rate = missing["default_rate"] * 100
    m_err = _ci_halfwidth(missing["default_rate"], missing["count"]) * 100

    ax.errorbar(x, rates, yerr=errs, fmt="-o", color=NEUTRAL, capsize=3, markersize=6)
    ax.errorbar([x_missing], [m_rate], yerr=[m_err], fmt="o", color=ABOVE, capsize=3, markersize=9)
    ax.text(x_missing, m_rate - m_err - 0.5, f"{m_rate:.1f}%\n(n={missing['count']:,.0f})", ha="center",
            va="top", fontsize=9, color=ABOVE)
    add_reference_line(ax, overall * 100, axis="y")
    ax.set_xticks(list(x) + [x_missing], EMP_TICKS + ["Not\nreported"])
    ax.set_ylim(np.floor(min(rates.min(), m_rate - m_err) - 3), np.ceil(max(rates.max(), m_rate + m_err) + 1))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.0f}%"))
    ax.set_xlabel("Years of employment")
    ax.set_ylabel("Default rate (%)")
    ax.text(0.02, 0.03, "Y-axis does not start at zero", transform=ax.transAxes, fontsize=8, color=REFERENCE)


def _lay_out_states(states):
    """Project the lower 48 to Albers and place Alaska and Hawaii as insets."""
    conus = states[~states["STUSPS"].isin(["AK", "HI", "PR"])].to_crs(5070)
    minx, miny, maxx, maxy = conus.total_bounds
    width = maxx - minx

    def place(gdf, crs, scale, cx, cy):
        geoms = gdf.to_crs(crs).geometry.scale(scale, scale, origin="center")
        c = geoms.union_all().centroid
        return list(geoms.translate(cx - c.x, cy - c.y))

    ak = states[states["STUSPS"] == "AK"]
    hi = states[states["STUSPS"] == "HI"]
    geoms = (list(conus.geometry)
             + place(ak, 3338, 0.35, minx + 0.10 * width, miny + 0.05 * width)
             + place(hi, "ESRI:102007", 1.0, minx + 0.30 * width, miny))
    data = pd.concat([pd.DataFrame(g.drop(columns="geometry")) for g in (conus, ak, hi)])
    return gpd.GeoDataFrame(data, geometry=geoms, crs=5070)


def plot_state_map(ax, t, overall, min_loans=MIN_LOANS, shapefile=STATES_SHAPEFILE):
    """Choropleth of default rate, diverging around the overall rate; thin states are hatched grey."""
    states = _lay_out_states(gpd.read_file(shapefile))
    states = states.merge(t.rename(columns={"category": "STUSPS"}), on="STUSPS", how="left")
    states["rate_pct"] = states["default_rate"].where(states["count"] >= min_loans) * 100

    known = states.dropna(subset=["rate_pct"])
    span = np.abs(known["rate_pct"] - overall * 100).max()
    norm = Normalize(overall * 100 - span, overall * 100 + span)

    states[states["rate_pct"].isna()].plot(ax=ax, facecolor="#D9D9D9", edgecolor="white", hatch="///", linewidth=0.5)
    known.plot(ax=ax, column="rate_pct", cmap=DIVERGING_CMAP, norm=norm, edgecolor="white", linewidth=0.5)

    ranked = known[known["STUSPS"] != "DC"].sort_values("rate_pct")
    for _, row in pd.concat([ranked.head(3), ranked.tail(3)]).iterrows():
        p = row.geometry.representative_point()
        ax.annotate(row["STUSPS"], (p.x, p.y), ha="center", va="center", fontsize=8, fontweight="bold", color="white")

    cbar = ax.figure.colorbar(ScalarMappable(norm=norm, cmap=DIVERGING_CMAP), ax=ax, orientation="horizontal",
                              shrink=0.6, pad=0.02, aspect=30)
    cbar.ax.xaxis.set_major_formatter(StrMethodFormatter("{x:.0f}%"))
    cbar.set_label(f"Default rate (%); center = overall {overall:.1%}")
    ax.set_axis_off()
    if states["rate_pct"].isna().any():
        ax.text(0.02, 0.02, f"Hatched: fewer than {min_loans:,} loans", transform=ax.transAxes, fontsize=8, color=REFERENCE)


PANELS = [
    ("Loan Term", "term", plot_term),
    ("Home Ownership", "home_ownership", plot_home_ownership),
    ("Verification Status", "verification_status", plot_verification),
    ("Loan Purpose", "purpose", plot_purpose),
    ("Employment Length", "emp_length", plot_emp_length),
    ("Borrower State", "addr_state", plot_state_map),
]


def plot_categorical_grid(cat_summary, overall, figsize=(18, 10)):
    fig, axs = plt.subplots(2, 3, figsize=figsize)
    axs = axs.flatten()
    for ax, (title, feature, panel) in zip(axs, PANELS):
        panel(ax, cat_summary[cat_summary["feature"] == feature], overall)
        ax.set_title(title)
    fig.suptitle("Default Rate by Borrower and Loan Characteristics (Resolved Loans)")
    fig.text(0.5, 0.005, f"Dashed line = overall default rate ({overall:.1%}). "
             "Brick red = above overall, steel blue = below.", ha="center", fontsize=10, color=REFERENCE)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig, axs
