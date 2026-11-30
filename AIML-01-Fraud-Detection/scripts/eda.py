"""Print reproducible EDA checks for the PaySim or demo transaction dataset."""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/transactions.csv"))
    args = parser.parse_args()
    df = pd.read_csv(args.data)
    fraud_rate = df.is_fraud.mean()
    print(f"Rows: {len(df):,}")
    print(f"Fraud positives: {int(df.is_fraud.sum()):,} ({fraud_rate:.3%})")
    print(f"Imbalance ratio: 1 fraud to {(1 - fraud_rate) / max(fraud_rate, 1e-9):.1f} non fraud transactions")
    print("\nFraud rate by transaction type:")
    print((df.groupby("transaction_type").is_fraud.agg(["count", "mean"]).rename(columns={"mean": "fraud_rate"})).to_string())
    print("\nAmount quantiles by class:")
    print(df.groupby("is_fraud").amount.quantile([.5, .9, .99]).unstack().to_string())
    print("\nMissing values:")
    print(df.isna().sum().loc[lambda series: series.gt(0)].to_string() or "None")
    print("\nRecommendation: stratify train and validation splits; use class weighting; report PR AUC and precision at review capacity, not accuracy.")


if __name__ == "__main__":
    main()
