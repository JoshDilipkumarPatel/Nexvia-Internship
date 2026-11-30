"""Automated edge inference and telemetry latency benchmark for the Two-Stage Recommender."""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _summarize_latencies(samples_ms: list[float]) -> dict[str, float]:
    import numpy as np

    arr = np.asarray(samples_ms, dtype="float64")
    p50, p90, p95, p99 = np.percentile(arr, [50, 90, 95, 99])
    return {
        "p50": round(float(p50), 6),
        "p90": round(float(p90), 6),
        "p95": round(float(p95), 6),
        "p99": round(float(p99), 6),
        "mean": round(float(np.mean(arr)), 6),
        "min": round(float(np.min(arr)), 6),
        "max": round(float(np.max(arr)), 6),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    from recommender.config import settings

    parser = argparse.ArgumentParser(description="Benchmark edge inference and telemetry latencies.")
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"), help="Path to artifacts directory.")
    parser.add_argument(
        "--rounds",
        "--trials",
        dest="rounds",
        type=int,
        default=50,
        help="Number of timed benchmark rounds (>= 1).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/edge_benchmark.json"),
        help="Output JSON report path.",
    )
    parser.add_argument("--limit", type=int, default=10, help="Final slate size (>= 1).")
    parser.add_argument(
        "--candidate-count",
        type=int,
        default=settings.candidate_count,
        help="Number of stage-1 candidates to retrieve (>= 1).",
    )
    parser.add_argument(
        "--diversity-lambda",
        type=float,
        default=0.75,
        help="MMR diversity trade-off lambda in [0.0, 1.0].",
    )
    parser.add_argument("--user-id", type=str, default="1", help="Target user ID for inference benchmarking.")
    parser.add_argument(
        "--telemetry-batch",
        type=int,
        default=100,
        help="Number of telemetry events per benchmark round (>= 1).",
    )
    parser.add_argument(
        "--max-slate-p95-ms",
        type=float,
        default=45.0,
        help="End-to-end slate generation P95 latency SLA threshold in milliseconds.",
    )
    parser.add_argument(
        "--enforce-sla",
        action="store_true",
        help="Exit with non-zero status if end-to-end P95 latency exceeds --max-slate-p95-ms.",
    )

    args = parser.parse_args(argv)
    if args.rounds < 1:
        parser.error("--rounds must be >= 1")
    if args.limit < 1:
        parser.error("--limit must be >= 1")
    if args.candidate_count < 1:
        parser.error("--candidate-count must be >= 1")
    if not (0.0 <= args.diversity_lambda <= 1.0):
        parser.error("--diversity-lambda must be between 0.0 and 1.0")
    if args.telemetry_batch < 1:
        parser.error("--telemetry-batch must be >= 1")
    if args.max_slate_p95_ms <= 0.0:
        parser.error("--max-slate-p95-ms must be > 0.0")
    return args


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    from recommender.service.recommender import TwoStageRecommender
    from recommender.service.telemetry import AsyncTelemetryBuffer

    engine = TwoStageRecommender(args.artifacts)
    user_id = args.user_id
    if engine.known_users and user_id not in engine.known_users and user_id == "1":
        user_id = sorted(engine.known_users)[0]

    sample_clicks: list[str] | None = None
    if engine.item_ids:
        valid_items = [item for item in engine.item_ids if not engine.item_to_idx or item in engine.item_to_idx]
        if len(valid_items) >= 3:
            sample_clicks = valid_items[:3]

    # Warmup passes so TF graphs, FAISS, and caches are hot before timed rounds.
    for _ in range(2):
        warm_cands = engine.candidates(user_id, count=args.candidate_count, recent_clicks=sample_clicks)
        warm_ranked = engine.rank(user_id, warm_cands, variant="treatment", force_ranker=True)
        if engine.wide_and_deep_fn is not None:
            engine.rank(user_id, warm_cands, variant="control", force_ranker=True)
        engine.rerank_diversity(warm_ranked, limit=args.limit, diversity_lambda=args.diversity_lambda)

    retrieval_ms: list[float] = []
    ranking_ms: list[float] = []
    ranking_control_ms: list[float] = []
    diversity_ms: list[float] = []
    end_to_end_ms: list[float] = []

    for _ in range(args.rounds):
        t0 = time.perf_counter()
        cands = engine.candidates(user_id, count=args.candidate_count, recent_clicks=sample_clicks)
        retrieval_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        ranked = engine.rank(user_id, cands, variant="treatment", force_ranker=True)
        ranking_ms.append((time.perf_counter() - t0) * 1000.0)

        if engine.wide_and_deep_fn is not None:
            t0 = time.perf_counter()
            engine.rank(user_id, cands, variant="control", force_ranker=True)
            ranking_control_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        _ = engine.rerank_diversity(ranked, limit=args.limit, diversity_lambda=args.diversity_lambda)
        diversity_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        e2e_cands = engine.candidates(user_id, count=args.candidate_count, recent_clicks=sample_clicks)
        e2e_ranked = engine.rank(user_id, e2e_cands, variant="treatment", force_ranker=True)
        _ = engine.rerank_diversity(e2e_ranked, limit=args.limit, diversity_lambda=args.diversity_lambda)
        end_to_end_ms.append((time.perf_counter() - t0) * 1000.0)

    telemetry_enqueue_ms: list[float] = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_event_file = Path(tmp_dir) / "telemetry_bench.jsonl"
        bench_buffer = AsyncTelemetryBuffer(batch_size=min(256, max(1, args.telemetry_batch)))

        # Warmup telemetry buffer & OS page cache
        for idx in range(5):
            bench_buffer.enqueue(
                tmp_event_file,
                {
                    "request_id": f"warmup_{idx}",
                    "user_id": user_id,
                    "item_id": str(idx + 1),
                    "variant": "treatment",
                    "event_type": "click",
                    "timestamp": time.time(),
                },
            )
        bench_buffer.flush(tmp_event_file)
        if tmp_event_file.exists():
            tmp_event_file.unlink()
        bench_buffer.clear()

        total_events = args.rounds * args.telemetry_batch
        base_ts = time.time()
        t_tel_total_start = time.perf_counter()
        for round_idx in range(args.rounds):
            for event_idx in range(args.telemetry_batch):
                record = {
                    "request_id": f"bench_{round_idx}_{event_idx}",
                    "user_id": user_id,
                    "item_id": str((event_idx % 200) + 1),
                    "variant": "treatment",
                    "event_type": "exposure",
                    "timestamp": base_ts,
                }
                t_enq_start = time.perf_counter_ns()
                bench_buffer.enqueue(tmp_event_file, record)
                t_enq_end = time.perf_counter_ns()
                telemetry_enqueue_ms.append((t_enq_end - t_enq_start) / 1_000_000.0)
            bench_buffer.flush(tmp_event_file)
        t_tel_total_sec = max(time.perf_counter() - t_tel_total_start, 1e-9)
        throughput_eps = total_events / t_tel_total_sec

    retrieval_summary = _summarize_latencies(retrieval_ms)
    ranking_summary = _summarize_latencies(ranking_ms)
    diversity_summary = _summarize_latencies(diversity_ms)
    end_to_end_summary = _summarize_latencies(end_to_end_ms)
    telemetry_summary = _summarize_latencies(telemetry_enqueue_ms)
    telemetry_summary["p95_us"] = round(telemetry_summary["p95"] * 1000.0, 3)
    telemetry_summary["throughput_events_per_sec"] = round(throughput_eps, 2)

    report: dict[str, Any] = {
        "artifacts": str(args.artifacts),
        "user_id": user_id,
        "rounds": args.rounds,
        "limit": args.limit,
        "candidate_count": args.candidate_count,
        "diversity_lambda": args.diversity_lambda,
        "telemetry_batch": args.telemetry_batch,
        "unit": "ms",
        "retrieval": retrieval_summary,
        "ranking": ranking_summary,
        "diversity": diversity_summary,
        "telemetry": telemetry_summary,
        "end_to_end": end_to_end_summary,
        "sla": {
            "max_slate_p95_ms": args.max_slate_p95_ms,
            "actual_slate_p95_ms": end_to_end_summary["p95"],
            "passed": end_to_end_summary["p95"] <= args.max_slate_p95_ms,
        },
    }
    if ranking_control_ms:
        report["ranking_control"] = _summarize_latencies(ranking_control_ms)
    return report


def _print_summary(report: dict[str, Any], output_path: Path) -> None:
    print(f"Edge Inference Benchmark Summary (rounds={report['rounds']}, output={output_path})")
    print(f"{'Stage':<18} {'P50 (ms)':>10} {'P90 (ms)':>10} {'P95 (ms)':>10} {'P99 (ms)':>10} {'Mean (ms)':>10}")
    print("-" * 74)
    for stage in ("retrieval", "ranking", "diversity", "telemetry", "end_to_end"):
        stats = report[stage]
        print(
            f"{stage:<18} "
            f"{stats['p50']:>10.4f} "
            f"{stats['p90']:>10.4f} "
            f"{stats['p95']:>10.4f} "
            f"{stats['p99']:>10.4f} "
            f"{stats['mean']:>10.4f}"
        )
    if "ranking_control" in report:
        stats = report["ranking_control"]
        print(
            f"{'ranking_control':<18} "
            f"{stats['p50']:>10.4f} "
            f"{stats['p90']:>10.4f} "
            f"{stats['p95']:>10.4f} "
            f"{stats['p99']:>10.4f} "
            f"{stats['mean']:>10.4f}"
        )
    print(
        f"Telemetry P95: {report['telemetry']['p95_us']:.3f} us | "
        f"Throughput: {report['telemetry']['throughput_events_per_sec']:.1f} events/s | "
        f"SLA passed: {report['sla']['passed']}"
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = run_benchmark(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _print_summary(report, args.output)
    if args.enforce_sla and not report["sla"]["passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
