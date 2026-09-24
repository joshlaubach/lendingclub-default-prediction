#!/usr/bin/env python
"""Batch scoring CLI: score raw loan data with the deployed LR model.

    python scripts/run_pipeline.py --input new_loans.csv --output scores.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.load_data import load_config
from src.pipeline.score import load_artifacts, score_batch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Path to a raw loan CSV")
    parser.add_argument("--output", required=True, help="Path to write scored CSV")
    args = parser.parse_args()

    config = load_config()
    lr_result, woe_map = load_artifacts(config)

    df_raw = pd.read_csv(args.input, low_memory=False)
    scored = score_batch(df_raw, lr_result, woe_map, config)
    scored.to_csv(args.output, index=False)
    print(f"scored {len(scored)} rows -> {args.output}")


if __name__ == "__main__":
    main()
