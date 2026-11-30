from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime

from app.config import get_settings
from app.schemas import CaseUpdate, ScoreResponse, Transaction


def _db_path() -> str:
    return get_settings().database_url.removeprefix("sqlite:///")


def initialize() -> None:
    with sqlite3.connect(_db_path()) as conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS cases (
                transaction_id TEXT PRIMARY KEY, created_at TEXT NOT NULL,
                customer_id TEXT NOT NULL, account_id TEXT NOT NULL,
                amount REAL NOT NULL, fraud_score REAL NOT NULL,
                decision TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'open',
                feedback_label TEXT, analyst_note TEXT, reasons_json TEXT NOT NULL
            )"""
        )


def save_if_alert(tx: Transaction, score: ScoreResponse) -> None:
    if score.decision == "approve":
        return
    with sqlite3.connect(_db_path()) as conn:
        conn.execute(
            """INSERT OR REPLACE INTO cases
            (transaction_id, created_at, customer_id, account_id, amount, fraud_score, decision, status, reasons_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, 'open', ?)""",
            (tx.transaction_id, datetime.now(UTC).isoformat(), tx.customer_id, tx.account_id,
             tx.amount, score.fraud_score, score.decision, json.dumps(score.reasons)),
        )


def list_cases(limit: int = 100) -> list[dict]:
    with sqlite3.connect(_db_path()) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM cases ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
    return [{**dict(row), "reasons": json.loads(row["reasons_json"])} for row in rows]


def update_case(transaction_id: str, patch: CaseUpdate) -> dict | None:
    with sqlite3.connect(_db_path()) as conn:
        conn.execute(
            "UPDATE cases SET status = ?, feedback_label = ?, analyst_note = ? WHERE transaction_id = ?",
            (patch.status, patch.feedback_label, patch.analyst_note, transaction_id),
        )
    return next((case for case in list_cases(1000) if case["transaction_id"] == transaction_id), None)
