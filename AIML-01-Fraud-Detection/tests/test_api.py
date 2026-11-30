from datetime import UTC, datetime
from fastapi.testclient import TestClient

from app.config import get_settings
from app.main import app


def test_score_returns_explainable_result(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path}/cases.db")
    get_settings.cache_clear()
    with TestClient(app) as client:
        response = client.post("/v1/score", json={
            "transaction_id": "test_1", "event_time": datetime.now(UTC).isoformat(),
            "customer_id": "customer", "account_id": "account", "merchant_id": "merchant",
            "card_id": "card", "device_id": "device", "location": "Pune", "amount": 1000,
            "balance_before": 2000, "balance_after": 1000,
        })
    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["fraud_score"] <= 1
    assert body["reasons"]
