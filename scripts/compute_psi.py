#!/usr/bin/env python
"""PSI drift check for the application-time model: compare the predicted-PD distribution
of a new loan file with a reference population.

    python scripts/compute_psi.py --new_data new_loans.csv
    python scripts/compute_psi.py --new_data new_loans.csv --reference other_reference.csv

The default reference is the 2015 validation population (data/processed/val.csv, written
by Notebook 2), the same reference the frozen test evaluation used for PSI. Both files are
validated and scored with the same model.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run_pipeline import read_csv

from src.data.load_data import load_config
from src.monitoring.psi import psi_report
from src.pipeline.score import InputError, load_application_scorer, score_application_batch

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--new_data", required=True, help="Path to a raw loan CSV to check for drift")
    parser.add_argument("--reference", help="Raw loan CSV to compare against (default: data/processed/val.csv)")
    args = parser.parse_args()

    config = load_config()
    reference = args.reference or str(PROJECT_ROOT / config["paths"]["processed_data"] / "val.csv")
    try:
        scorer = load_application_scorer(config)
        ref_scores, _ = score_application_batch(read_csv(reference), scorer, config, with_reasons=False)
        new_scores, warnings = score_application_batch(read_csv(args.new_data), scorer, config, with_reasons=False)
        report = psi_report(ref_scores["predicted_pd"], new_scores["predicted_pd"], config)
    except (InputError, ValueError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    for note in warnings:
        print(f"warning: {note}", file=sys.stderr)
    status = "ALERT: drift above threshold" if report["alert"] else "OK: within threshold"
    print(f"PSI = {report['psi']:.4f} ({status}), {len(new_scores)} new rows against {len(ref_scores)} reference rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
