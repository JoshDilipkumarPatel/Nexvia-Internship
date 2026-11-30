"""Online feature computation with an optional Feast-compatible feature view.

The in-memory implementation is deliberate for the demo: it has the same
feature names as the Feast definitions and can be replaced by Feast's online
store without changing model inputs or API contracts.
"""
from __future__ import annotations

from collections import defaultdict, deque
from datetime import timedelta
from typing import Deque

from app.schemas import FeatureVector, Transaction


TYPE_CODES = {"CASH_IN": 0, "CASH_OUT": 1, "DEBIT": 2, "PAYMENT": 3, "TRANSFER": 4}


class OnlineFeatureStore:
    def __init__(self) -> None:
        self.history: dict[str, Deque[Transaction]] = defaultdict(deque)
        self.devices: dict[str, set[str]] = defaultdict(set)
        self.locations: dict[str, set[str]] = defaultdict(set)

    def get_features(self, tx: Transaction, mutate: bool = False) -> FeatureVector:
        events = self.history[tx.customer_id]
        cutoff = tx.event_time - timedelta(hours=1)
        while events and events[0].event_time < cutoff:
            events.popleft()

        previous = list(events)
        historical_amounts = [item.amount for item in previous]
        customer_avg = sum(historical_amounts) / len(historical_amounts) if historical_amounts else tx.amount
        device_seen = not tx.device_id or tx.device_id in self.devices[tx.customer_id]
        location_seen = not tx.location or tx.location in self.locations[tx.customer_id]
        delta = abs(tx.balance_before - tx.balance_after)
        features = FeatureVector(
            amount=tx.amount,
            amount_to_customer_avg=round(tx.amount / max(customer_avg, 1.0), 5),
            txns_1h=len(previous),
            amount_1h=round(sum(historical_amounts), 2),
            new_device=int(not device_seen),
            new_location=int(not location_seen),
            balance_delta_ratio=round(delta / max(tx.balance_before, 1.0), 5),
            transaction_type_code=TYPE_CODES.get(tx.transaction_type, 4),
        )
        if mutate:
            events.append(tx)
            if tx.device_id:
                self.devices[tx.customer_id].add(tx.device_id)
            if tx.location:
                self.locations[tx.customer_id].add(tx.location)
        return features


online_features = OnlineFeatureStore()


def feature_columns() -> list[str]:
    return list(FeatureVector.model_fields)
