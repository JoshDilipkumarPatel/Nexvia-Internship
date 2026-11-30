"""Prepare PaySim data or create a deterministic demo dataset.

Download `PS_20174392719_1491204439457_log.csv` from Kaggle and provide it
with --input to use the real PaySim source. Kaggle authentication is never
required to run the demo fallback.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def synthetic(rows: int, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    customer = rng.integers(1, max(250, rows // 12), rows)
    steps = rng.integers(1, 744, rows)
    tx_type = rng.choice(["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"], rows,
                         p=[.18, .2, .07, .4, .15])
    amount = np.round(rng.lognormal(7.1, 1.0, rows), 2)
    device = [f"device_{x}" for x in (customer + rng.integers(0, 4, rows))]
    location = [f"city_{x}" for x in rng.integers(1, 30, rows)]
    # Fraud is intentionally rare, approximately 0.7 percent, with explainable signals.
    risky = ((amount > np.quantile(amount, .985)) & (tx_type == "TRANSFER")) | (rng.random(rows) < .003)
    return pd.DataFrame({
        "transaction_id": [f"demo_{i:07d}" for i in range(rows)], "step": steps,
        "customer_id": [f"C{x:06d}" for x in customer], "account_id": [f"A{x:06d}" for x in customer],
        "merchant_id": [f"M{x:04d}" for x in rng.integers(1, 500, rows)],
        "card_id": [f"card_{x}" for x in customer], "device_id": device, "location": location,
        "transaction_type": tx_type, "amount": amount, "balance_before": amount * rng.uniform(2, 20, rows),
        "balance_after": amount * rng.uniform(0, 10, rows), "is_fraud": risky.astype(int),
    })


def from_paysim(path: Path, max_rows: int | None = None) -> pd.DataFrame:
    # `nrows` allows a laptop sized, reproducible time ordered slice of the
    # real 6.36 million record source without loading its 500 MB CSV at once.
    df = pd.read_csv(path, nrows=max_rows)
    required = {"step", "type", "amount", "nameOrig", "nameDest", "oldbalanceOrg", "newbalanceOrig", "isFraud"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"PaySim source is missing columns: {sorted(missing)}")
    return pd.DataFrame({
        "transaction_id": [f"paysim_{i}" for i in range(len(df))], "step": df.step,
        "customer_id": df.nameOrig, "account_id": df.nameOrig, "merchant_id": df.nameDest,
        "card_id": df.nameOrig, "device_id": "unknown", "location": "unknown",
        "transaction_type": df.type, "amount": df.amount, "balance_before": df.oldbalanceOrg,
        "balance_after": df.newbalanceOrig, "is_fraud": df.isFraud.astype(int),
    })


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, help="Downloaded PaySim CSV")
    parser.add_argument("--rows", type=int, default=30000)
    parser.add_argument("--max-rows", type=int, help="Maximum real PaySim rows to prepare")
    parser.add_argument("--output", type=Path, default=Path("data/transactions.csv"))
    args = parser.parse_args()
    df = from_paysim(args.input, args.max_rows) if args.input else synthetic(args.rows)
    args.output.parent.mkdir(exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"Wrote {len(df):,} transactions to {args.output}; fraud rate: {df.is_fraud.mean():.3%}")


if __name__ == "__main__":
    main()
