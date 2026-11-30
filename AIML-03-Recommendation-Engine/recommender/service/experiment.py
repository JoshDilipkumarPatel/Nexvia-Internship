from __future__ import annotations

import hashlib


def assign_variant(user_id: int | str, salt: str = "rec_v1", *, experiment: str | None = None) -> str:
    """Stable 50/50 assignment; no cross-request experiment contamination."""
    effective_salt = experiment if experiment is not None else salt
    bucket = int(hashlib.sha256(f"{effective_salt}:{user_id}".encode()).hexdigest()[:8], 16) % 100
    return "control" if bucket < 50 else "treatment"
