"""Replay transaction events to Kafka, or directly to the API without Kafka."""
from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
import time
import pandas as pd
import requests


def payload(row: pd.Series, offset: int) -> dict:
    return {
        "transaction_id": row.transaction_id, "event_time": (datetime.now(UTC) + timedelta(seconds=offset)).isoformat(),
        "customer_id": row.customer_id, "account_id": row.account_id, "merchant_id": row.merchant_id,
        "card_id": row.card_id, "device_id": row.device_id, "location": row.location,
        "transaction_type": row.transaction_type, "amount": float(row.amount),
        "balance_before": float(row.balance_before), "balance_after": float(row.balance_after),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/transactions.csv"))
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--rate", type=float, default=20, help="events per second")
    parser.add_argument("--api-url", default="http://localhost:8000/v1/score")
    parser.add_argument("--kafka", action="store_true")
    parser.add_argument("--bootstrap", default="localhost:9092")
    parser.add_argument("--topic", default="transactions")
    args = parser.parse_args()
    producer = None
    if args.kafka:
        from confluent_kafka import Producer
        producer = Producer({"bootstrap.servers": args.bootstrap})
    for offset, (_, row) in enumerate(pd.read_csv(args.data).head(args.limit).iterrows()):
        event = payload(row, offset)
        if producer:
            producer.produce(args.topic, key=event["customer_id"], value=json.dumps(event)); producer.poll(0)
        else:
            response = requests.post(args.api_url, json=event, timeout=5)
            response.raise_for_status()
            print(f"{event['transaction_id']}: {response.json()['decision']}")
        time.sleep(1 / args.rate)
    if producer:
        producer.flush()


if __name__ == "__main__":
    main()
