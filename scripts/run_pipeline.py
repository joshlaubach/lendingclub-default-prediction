#!/usr/bin/env python
"""Batch scoring CLI for the application-time model (final_model.version in config.yaml).

    python scripts/run_pipeline.py --input new_loans.csv --output scores.csv

The input is a CSV of LendingClub-format loan rows. The output has one row per input row:
predicted_pd, an illustrative risk_tier, and reason_1 to reason_3 (the inputs that raised
the estimate most). Invalid input stops the run with a message; unseen categories and
values outside the training range are scored and listed as warnings.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.load_data import load_config
from src.pipeline.score import InputError, load_application_scorer, score_application_batch


def read_csv(path: str) -> pd.DataFrame:
    try:
        return pd.read_csv(path, low_memory=False)
    except FileNotFoundError:
        raise InputError(f"file not found: {path}") from None
    except pd.errors.EmptyDataError:
        raise InputError(f"{path} is empty") from None
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise InputError(f"{path} is not a readable CSV: {exc}") from None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="Path to a raw loan CSV")
    parser.add_argument("--output", required=True, help="Path to write the scored CSV")
    args = parser.parse_args()

    config = load_config()
    try:
        scorer = load_application_scorer(config)
        scored, warnings = score_application_batch(read_csv(args.input), scorer, config)
    except InputError as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    for note in warnings:
        print(f"warning: {note}", file=sys.stderr)
    scored.to_csv(args.output, index=False)
    print(f"scored {len(scored)} rows with {config['final_model']['version']} -> {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
