"""Compare offline variants and stop promotion when treatment regresses."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from recommender.contracts import RankingPolicyContract
from .offline import evaluate_predictions


def evaluate(path: Path, k: int) -> dict[str, float]:
    """Evaluate offline JSONL predictions using the shared evaluation implementation."""
    return evaluate_predictions(path, k)


def _extract_retrieval_recall(metrics_data: dict[str, Any]) -> float | None:
    for key in ("retrieval_recall_at_100", "validation_recall_at_100"):
        if key in metrics_data and metrics_data[key] is not None:
            return float(metrics_data[key])
    return None


def _extract_p95_latency(latency_data: dict[str, Any]) -> float | None:
    for key in ("p95_latency_ms", "p95_ms"):
        if key in latency_data and latency_data[key] is not None:
            return float(latency_data[key])
    return None


def _load_optional_json(path: Path | None, flag_name: str) -> dict[str, Any]:
    if path is None:
        return {}
    if not path.exists():
        raise FileNotFoundError(f"{flag_name} file not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{flag_name} must contain a JSON object: {path}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate ranking-model promotion using held-out ranking metrics")
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--treatment", type=Path, required=True)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--min-recall-delta", type=float, default=0.0)
    parser.add_argument("--min-ndcg-delta", type=float, default=0.0)
    parser.add_argument("--min-recall", type=float, default=None, help="Minimum treatment Recall@k threshold")
    parser.add_argument("--min-ndcg", type=float, default=None, help="Minimum treatment NDCG@k threshold")
    parser.add_argument("--min-auc", type=float, default=None, help="Minimum treatment AUC-ROC threshold")
    parser.add_argument("--max-ece", type=float, default=None, help="Maximum allowed treatment calibration ECE")
    parser.add_argument("--metrics", type=Path, default=None, help="Optional ranker metrics.json for calibrated val AUC/ECE")
    parser.add_argument("--retrieval-metrics", type=Path, default=None, help="Optional retrieval metrics.json for Recall@100 gating")
    parser.add_argument("--min-retrieval-recall", type=float, default=None, help="Minimum retrieval Recall@100 threshold")
    parser.add_argument("--p95-latency-ms", type=float, default=None, help="Observed p95 latency in milliseconds")
    parser.add_argument("--latency-report", type=Path, default=None, help="Optional JSON benchmark report containing p95_ms/p95_latency_ms")
    parser.add_argument("--max-p95-latency-ms", type=float, default=None, help="Maximum allowed p95 latency in milliseconds")
    parser.add_argument("--policy", type=Path, help="ranking_policy.json to update only if treatment passes")
    args = parser.parse_args()

    control, treatment = evaluate(args.control, args.k), evaluate(args.treatment, args.k)
    recall_key, ndcg_key = f"recall@{args.k}", f"ndcg@{args.k}"
    deltas = {
        "recall_delta": treatment[recall_key] - control[recall_key],
        "ndcg_delta": treatment[ndcg_key] - control[ndcg_key],
    }

    gate_checks: dict[str, dict[str, Any]] = {
        "min_recall_delta": {
            "threshold": args.min_recall_delta,
            "actual": deltas["recall_delta"],
            "passed": deltas["recall_delta"] >= args.min_recall_delta,
        },
        "min_ndcg_delta": {
            "threshold": args.min_ndcg_delta,
            "actual": deltas["ndcg_delta"],
            "passed": deltas["ndcg_delta"] >= args.min_ndcg_delta,
        },
    }

    if args.min_recall is not None:
        gate_checks["min_recall"] = {
            "threshold": args.min_recall,
            "actual": treatment[recall_key],
            "passed": treatment[recall_key] >= args.min_recall,
        }
    if args.min_ndcg is not None:
        gate_checks["min_ndcg"] = {
            "threshold": args.min_ndcg,
            "actual": treatment[ndcg_key],
            "passed": treatment[ndcg_key] >= args.min_ndcg,
        }

    metrics_data = _load_optional_json(args.metrics, "--metrics")
    auc_value = metrics_data.get("val_auc", treatment.get("auc_roc"))
    ece_value = metrics_data.get("val_ece", treatment.get("ece"))

    if args.min_auc is not None:
        gate_checks["min_auc"] = {
            "threshold": args.min_auc,
            "actual": float(auc_value) if auc_value is not None else None,
            "passed": auc_value is not None and float(auc_value) >= args.min_auc,
        }
    if args.max_ece is not None:
        gate_checks["max_ece"] = {
            "threshold": args.max_ece,
            "actual": float(ece_value) if ece_value is not None else None,
            "passed": ece_value is not None and float(ece_value) <= args.max_ece,
        }

    retrieval_data = _load_optional_json(args.retrieval_metrics, "--retrieval-metrics")
    retrieval_recall = _extract_retrieval_recall(retrieval_data)
    if args.min_retrieval_recall is not None:
        gate_checks["min_retrieval_recall"] = {
            "threshold": args.min_retrieval_recall,
            "actual": retrieval_recall,
            "passed": retrieval_recall is not None and retrieval_recall >= args.min_retrieval_recall,
        }

    latency_data = _load_optional_json(args.latency_report, "--latency-report")
    observed_p95_latency = (
        float(args.p95_latency_ms)
        if args.p95_latency_ms is not None
        else _extract_p95_latency(latency_data)
    )
    if args.max_p95_latency_ms is not None:
        gate_checks["max_p95_latency_ms"] = {
            "threshold": args.max_p95_latency_ms,
            "actual": observed_p95_latency,
            "passed": observed_p95_latency is not None and observed_p95_latency <= args.max_p95_latency_ms,
        }

    passed = all(check["passed"] for check in gate_checks.values())

    report: dict[str, Any] = {
        "control": control,
        "treatment": treatment,
        "deltas": deltas,
        "validation_metrics": metrics_data if metrics_data else None,
        "retrieval_metrics": retrieval_data if retrieval_data else None,
        "p95_latency_ms": observed_p95_latency,
        "gate_checks": gate_checks,
        "promotion_passed": passed,
    }
    print(json.dumps(report, indent=2))
    if not passed:
        raise SystemExit("Treatment failed offline promotion gate")
    if args.policy:
        policy_model = RankingPolicyContract(
            status="promoted",
            reason="Passed chronological offline promotion gate",
            control=control,
            treatment=treatment,
            deltas=deltas,
            validation_metrics=metrics_data if metrics_data else None,
            gate_checks=gate_checks,
        )
        args.policy.parent.mkdir(parents=True, exist_ok=True)
        args.policy.write_text(json.dumps(policy_model.model_dump(), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
