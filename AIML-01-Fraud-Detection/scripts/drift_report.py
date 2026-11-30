"""Create an Evidently data-drift report and signal a retraining candidate."""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, default=Path("data/transactions.csv"))
    parser.add_argument("--current", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("reports/drift.html"))
    args = parser.parse_args()
    from evidently import Report
    from evidently.presets import DataDriftPreset
    reference = pd.read_csv(args.reference)
    current = pd.read_csv(args.current)
    columns = ["amount", "balance_before", "balance_after", "transaction_type"]
    report = Report([DataDriftPreset()])
    result = report.run(reference_data=reference[columns], current_data=current[columns])
    args.output.parent.mkdir(exist_ok=True)
    result.save_html(str(args.output))
    metrics = result.dict()
    drifted = metrics.get("metrics", [{}])[0].get("value", {}).get("share_of_drifted_columns", 0)
    print(f"Drifted column share: {drifted:.1%}")
    if drifted >= .30:
        print("RETRAIN_TRIGGERED: drift threshold exceeded; schedule scripts/train_tabular.py")


if __name__ == "__main__":
    main()
