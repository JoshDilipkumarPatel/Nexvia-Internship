"""Lightweight graph-risk scorer and a PyG training entry point.

For serving, ring signals are computed from account, device, and card links.
The optional trainer in scripts/train_graph.py can replace this artifact with a
PyTorch Geometric model while retaining the same `score` interface.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import math

from app.schemas import Transaction


@dataclass
class GraphRiskScorer:
    account_devices: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    device_accounts: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    card_accounts: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    risky_accounts: set[str] = field(default_factory=set)

    def score(self, tx: Transaction) -> float:
        accounts_on_device = self.device_accounts[tx.device_id] if tx.device_id else set()
        accounts_on_card = self.card_accounts[tx.card_id] if tx.card_id else set()
        linked = accounts_on_device | accounts_on_card
        risky_neighbors = len(linked & self.risky_accounts)
        shared_identity = max(0, len(linked) - 1)
        # Sigmoid keeps a calibrated, blendable score in [0, 1].
        raw = -2.2 + 0.65 * min(shared_identity, 5) + 1.1 * risky_neighbors
        return round(1 / (1 + math.exp(-raw)), 5)

    def observe(self, tx: Transaction, confirmed_fraud: bool = False) -> None:
        if tx.device_id:
            self.account_devices[tx.account_id].add(tx.device_id)
            self.device_accounts[tx.device_id].add(tx.account_id)
        if tx.card_id:
            self.card_accounts[tx.card_id].add(tx.account_id)
        if confirmed_fraud:
            self.risky_accounts.add(tx.account_id)


graph_risk = GraphRiskScorer()
