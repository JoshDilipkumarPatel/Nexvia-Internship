from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import faiss
import numpy as np
import tensorflow as tf


def build_faiss_index(
    model_dir: Path,
    output_dir: Path,
    trials: int = 100,
    max_latency_ms: float = 5.0,
) -> dict[str, float]:
    vocab = json.loads((model_dir / "vocabularies.json").read_text(encoding="utf-8"))
    if not isinstance(vocab, dict):
        raise ValueError("Cannot build FAISS index: vocabularies.json must be a JSON object")
    items = vocab.get("items")
    if not isinstance(items, list) or not items:
        raise ValueError("Cannot build FAISS index: item vocabulary is empty")
    if trials < 1:
        raise ValueError("trials must be at least 1")

    item_model = tf.saved_model.load(str(model_dir / "item_tower"))
    fn = item_model.signatures["serve"]
    raw_embeddings = fn(ids=tf.constant([str(item) for item in items], dtype=tf.string))["embedding"].numpy()
    if raw_embeddings.ndim != 2 or raw_embeddings.shape[0] == 0:
        raise ValueError("Item tower returned empty embeddings")
    embeddings = raw_embeddings.astype("float32")

    # Verify embeddings dtype and L2 normalization
    if embeddings.dtype != np.float32:
        raise ValueError(f"Expected float32 embeddings, got {embeddings.dtype}")
    norms = np.linalg.norm(embeddings, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-5):
        raise ValueError(f"Item embeddings are not L2-normalized: min={norms.min():.6f}, max={norms.max():.6f}")

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    output_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(output_dir / "items.faiss"))
    (output_dir / "item_ids.json").write_text(json.dumps(items, indent=2), encoding="utf-8")
    np.save(output_dir / "item_embeddings.npy", embeddings)

    # Benchmark query latency over trials
    rng = np.random.default_rng(42)
    test_queries = rng.standard_normal((trials, dim), dtype="float32")
    test_queries /= np.linalg.norm(test_queries, axis=1, keepdims=True)

    k = min(100, index.ntotal)
    latencies = []
    for i in range(trials):
        q = test_queries[i : i + 1]
        t0 = time.perf_counter()
        index.search(q, k)
        latencies.append((time.perf_counter() - t0) * 1000.0)

    p50 = float(np.percentile(latencies, 50))
    p95 = float(np.percentile(latencies, 95))
    p99 = float(np.percentile(latencies, 99))
    print(f"FAISS IndexFlatIP built: {index.ntotal} items, dim={dim}")
    print(f"Query latency (top-{k} over {trials} trials): p50={p50:.4f}ms, p95={p95:.4f}ms, p99={p99:.4f}ms")

    latency_stats = {
        "p50_ms": p50,
        "p95_ms": p95,
        "p99_ms": p99,
        "trials": trials,
        "k": k,
        "ntotal": index.ntotal,
        "dim": dim,
    }
    (output_dir / "latency_benchmark.json").write_text(json.dumps(latency_stats, indent=2), encoding="utf-8")

    if p99 >= max_latency_ms:
        raise ValueError(f"FAISS p99 query latency ({p99:.3f}ms) exceeds max budget of {max_latency_ms}ms")

    return latency_stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build FAISS vector index from item embeddings")
    parser.add_argument("--model", type=Path, required=True, help="retrieval artifact directory")
    parser.add_argument("--output", type=Path, required=True, help="index output directory")
    parser.add_argument("--trials", type=int, default=100, help="number of latency benchmark trials")
    args = parser.parse_args()

    build_faiss_index(model_dir=args.model, output_dir=args.output, trials=args.trials)


if __name__ == "__main__":
    main()
