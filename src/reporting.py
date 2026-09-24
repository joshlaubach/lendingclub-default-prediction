"""Small helpers for turning a result into a saved report (a notebook's markdown or a file
under `reports/`). Not specific to any one notebook or domain.
"""

from __future__ import annotations

import pandas as pd


def markdown_table(df: pd.DataFrame, index: bool = False) -> str:
    """`df` as a GitHub-flavored Markdown table. Format and round values before calling."""
    frame = df.reset_index() if index else df
    header = [str(c) for c in frame.columns]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join(lines)
