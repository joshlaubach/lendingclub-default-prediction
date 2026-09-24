import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from src.visualization import categorical
from src.visualization.categorical import EMP_ORDER, PANELS, build_category_summary


@pytest.fixture
def summary():
    rng = np.random.default_rng(0)
    n = 4000
    res = pd.DataFrame({
        "term": rng.choice([" 36 months", " 60 months"], n),
        "home_ownership": rng.choice(["RENT", "OWN", "MORTGAGE", "NONE"], n, p=[0.4, 0.3, 0.29, 0.01]),
        "verification_status": rng.choice(["Verified", "Not Verified", "Source Verified"], n),
        "purpose": rng.choice(["debt_consolidation", "car", "wedding"], n),
        "emp_length": rng.choice(EMP_ORDER[:-1] + [None], n),
        "addr_state": rng.choice(["CA", "TX", "NY", "FL"], n),
        "is_default": rng.integers(0, 2, n),
    })
    return build_category_summary(res)


def test_summary_labels_missing_values(summary):
    emp = summary[summary["feature"] == "emp_length"]
    assert "Not reported" in set(emp["category"])
    assert summary["category"].notna().all()


@pytest.mark.parametrize("title, feature, panel", PANELS)
def test_panel_draws_on_axes(summary, title, feature, panel):
    if panel is categorical.plot_state_map and not categorical.STATES_SHAPEFILE.exists():
        pytest.skip("state shapefile not downloaded")
    fig, ax = plt.subplots()
    panel(ax, summary[summary["feature"] == feature], 0.2, **({"min_loans": 100} if feature in ("home_ownership", "purpose", "addr_state") else {}))
    assert ax.has_data() or feature == "addr_state"
    plt.close(fig)
