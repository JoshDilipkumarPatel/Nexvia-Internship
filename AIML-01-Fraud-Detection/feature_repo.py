"""Feast repository definitions.

Run `feast apply` from this repository once a registry and online store are
configured. The API uses the same columns defined here in demo mode.
"""
from datetime import timedelta
from feast import Entity, FeatureView, Field, FileSource
from feast.types import Float32, Int64

customer = Entity(name="customer_id", join_keys=["customer_id"])
source = FileSource(
    path="data/offline_features.parquet",
    timestamp_field="event_timestamp",
)
customer_risk_features = FeatureView(
    name="customer_risk_features",
    entities=[customer],
    ttl=timedelta(days=7),
    schema=[
        Field(name="amount_to_customer_avg", dtype=Float32),
        Field(name="txns_1h", dtype=Int64),
        Field(name="amount_1h", dtype=Float32),
        Field(name="new_device", dtype=Int64),
        Field(name="new_location", dtype=Int64),
    ],
    source=source,
    online=True,
)
