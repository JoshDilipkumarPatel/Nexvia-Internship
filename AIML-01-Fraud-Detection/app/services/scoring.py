from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from app.config import get_settings
from app.schemas import FeatureVector, ScoreResponse, Transaction
from app.services.features import feature_columns, online_features
from app.services.graph import graph_risk


class FraudScorer:
    def __init__(self) -> None:
        self.model: Any | None = None
        self.review_threshold: float | None = None
        self._load_model()

    def _load_model(self) -> None:
        path = get_settings().model_path
        if path.exists():
            artifact = joblib.load(path)
            if isinstance(artifact, dict) and "model" in artifact:
                self.model = artifact["model"]
                self.review_threshold = float(artifact.get("review_threshold", 0)) or None
            else:
                # Backwards compatible with early standalone model artifacts.
                self.model = artifact

    def _tabular_score(self, features: FeatureVector) -> float:
        if self.model is not None:
            vector = np.array([[getattr(features, name) for name in feature_columns()]])
            return float(self.model.predict_proba(vector)[0, 1])
        # Safe development fallback, never intended as a production model.
        risk = (
            0.28 * min(features.amount_to_customer_avg / 8, 1)
            + 0.22 * min(features.txns_1h / 10, 1)
            + 0.18 * features.new_device
            + 0.18 * features.new_location
            + 0.14 * min(features.balance_delta_ratio, 1)
        )
        return round(float(risk), 5)

    def score(self, tx: Transaction) -> ScoreResponse:
        features = online_features.get_features(tx)
        tabular = self._tabular_score(features)
        graph = graph_risk.score(tx)
        blended = round(0.78 * tabular + 0.22 * graph, 5)
        threshold = self.review_threshold or get_settings().fraud_threshold
        block_threshold = min(0.999, max(0.9, threshold + 0.005))
        decision = "block" if blended >= block_threshold else "review" if blended >= threshold else "approve"
        reasons: list[str] = []
        if features.amount_to_customer_avg >= 3:
            reasons.append("amount is high for this customer")
        if features.txns_1h >= 5:
            reasons.append("unusual transaction velocity")
        if features.new_device:
            reasons.append("first transaction from this device")
        if features.new_location:
            reasons.append("first transaction from this location")
        if graph >= 0.45:
            reasons.append("account is linked to a suspicious identity cluster")
        if not reasons:
            reasons.append("no material risk indicators found")
        online_features.get_features(tx, mutate=True)
        graph_risk.observe(tx)
        return ScoreResponse(
            transaction_id=tx.transaction_id,
            fraud_score=blended,
            tabular_score=round(tabular, 5),
            graph_score=graph,
            decision=decision,
            reasons=reasons,
            features=features,
        )


fraud_scorer = FraudScorer()
