"""Kafka consumer that forwards validated events to the scoring service."""
from __future__ import annotations
import json
import os
import requests
from confluent_kafka import Consumer


def main() -> None:
    consumer = Consumer({
        "bootstrap.servers": os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092"),
        "group.id": "sentinel-scorer", "auto.offset.reset": "earliest",
    })
    consumer.subscribe([os.getenv("KAFKA_TOPIC", "transactions")])
    url = os.getenv("SCORING_URL", "http://api:8000/v1/score")
    try:
        while True:
            message = consumer.poll(1.0)
            if message is None:
                continue
            if message.error():
                print(message.error()); continue
            response = requests.post(url, json=json.loads(message.value()), timeout=5)
            response.raise_for_status()
    finally:
        consumer.close()


if __name__ == "__main__":
    main()
