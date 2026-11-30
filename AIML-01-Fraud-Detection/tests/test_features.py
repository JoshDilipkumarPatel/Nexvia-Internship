from datetime import UTC, datetime, timedelta

from app.schemas import Transaction
from app.services.features import OnlineFeatureStore


def tx(identifier: str, when: datetime, amount: float, device: str = "d1") -> Transaction:
    return Transaction(
        transaction_id=identifier, event_time=when, customer_id="customer", account_id="account",
        merchant_id="merchant", card_id="card", device_id=device, location="Pune", amount=amount,
        balance_before=1000, balance_after=900,
    )


def test_velocity_and_new_device_are_computed_from_prior_events():
    store = OnlineFeatureStore()
    now = datetime.now(UTC)
    store.get_features(tx("one", now, 100), mutate=True)
    result = store.get_features(tx("two", now + timedelta(minutes=10), 400, "d2"))
    assert result.txns_1h == 1
    assert result.amount_to_customer_avg == 4
    assert result.new_device == 1
