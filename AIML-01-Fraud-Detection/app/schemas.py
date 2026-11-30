from datetime import datetime
from typing import Literal
from pydantic import BaseModel, Field


class Transaction(BaseModel):
    transaction_id: str
    event_time: datetime
    customer_id: str
    account_id: str
    merchant_id: str
    card_id: str | None = None
    device_id: str | None = None
    location: str | None = None
    transaction_type: str = "TRANSFER"
    amount: float = Field(gt=0)
    balance_before: float = Field(default=0, ge=0)
    balance_after: float = Field(default=0, ge=0)


class FeatureVector(BaseModel):
    amount: float
    amount_to_customer_avg: float
    txns_1h: int
    amount_1h: float
    new_device: int
    new_location: int
    balance_delta_ratio: float
    transaction_type_code: int


class ScoreResponse(BaseModel):
    transaction_id: str
    fraud_score: float
    tabular_score: float
    graph_score: float
    decision: Literal["approve", "review", "block"]
    reasons: list[str]
    features: FeatureVector


class CaseUpdate(BaseModel):
    status: Literal["open", "investigating", "closed"]
    feedback_label: Literal["fraud", "legitimate"] | None = None
    analyst_note: str | None = Field(default=None, max_length=1000)
