#!/usr/bin/env python
"""PSI drift monitoring CLI: compare a new scoring population's predicted-PD
distribution against the train population.

    python scripts/compute_psi.py --new_data new_loans.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.load_data import load_config
from src.monitoring.psi import psi_report
from src.pipeline.score import load_artifacts, score_batch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--new_data", required=True, help="Path to a raw loan CSV to check for drift")
    args = parser.parse_args()

    config = load_config()
    lr_result, woe_map = load_artifacts(config)

    project_root = Path(__file__).resolve().parents[1]
    train_raw = pd.read_csv(project_root / config["paths"]["processed_data"] / "train.csv", low_memory=False)
    train_scores = score_batch(train_raw, lr_result, woe_map, config)["predicted_pd"]

    new_raw = pd.read_csv(args.new_data, low_memory=False)
    new_scores = score_batch(new_raw, lr_result, woe_map, config)["predicted_pd"]

    report = psi_report(train_scores, new_scores, config)
    status = "ALERT: drift above threshold" if report["alert"] else "OK: within threshold"
    print(f"PSI = {report['psi']:.4f} ({status})")


if __name__ == "__main__":
    main()
