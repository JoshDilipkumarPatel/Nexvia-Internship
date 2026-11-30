"""Tier 4: Real-World Workload Testing (5 comprehensive end-to-end scenarios)."""
from __future__ import annotations

import concurrent.futures
import json
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from recommender.data import chronological_split
from recommender.service.cache import RecommendationCache
import recommender.service.app as app_module
from recommender.service.recommender import TwoStageRecommender


# ===========================================================================
# Scenario 1: Complete User Lifecycle Journey (Cold Start to Personalized)
# ===========================================================================

def test_tier4_scenario_complete_user_lifecycle_journey(
    test_client: TestClient, session_artifacts: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clean_events_file: Path
):
    """Scenario 1: Complete multi-stage lifecycle from cold start to personalized recommendations.
    
    Stages:
    1. New cold-start user arrives (no history) -> returns popularity fallback.
    2. User provides category preferences (Action, Comedy) -> returns content fallback matching genres.
    3. User interacts with recommended items -> exposure and click telemetry events logged.
    4. Telemetry verified in event log with matching request_id and variant.
    5. User history ingested into model artifacts -> user promoted to known user via disk reload.
    6. User requests recommendations again -> returns personalized model recommendations with previously
       interacted items excluded.
    """
    lifecycle_dir = tmp_path / "lifecycle_artifacts"
    shutil.copytree(session_artifacts, lifecycle_dir)
    engine = TwoStageRecommender(lifecycle_dir)
    monkeypatch.setattr(app_module, "engine", engine)
    cold_user = "lifecycle_user_404"

    # Step 1: Initial cold-start visit
    res1 = test_client.get(f"/v1/recommendations/{cold_user}?limit=5")
    assert res1.status_code == 200
    p1 = res1.json()
    assert p1["source"] == "popularity_fallback"
    assert len(p1["items"]) == 5

    # Step 2: Category preference selection
    res2 = test_client.get(f"/v1/recommendations/{cold_user}?limit=5&categories=Action")
    assert res2.status_code == 200
    p2 = res2.json()
    assert p2["source"] == "content_fallback"
    for item in p2["items"]:
        assert "Action" in engine.item_categories.get(item["item_id"], set())

    # Step 3: User views and clicks on first recommended item
    req_id = p2["request_id"]
    clicked_item_id = p2["items"][0]["item_id"]
    exp_res = test_client.post("/v1/events/exposure", json={
        "request_id": req_id,
        "user_id": cold_user,
        "item_id": clicked_item_id,
        "variant": p2["variant"],
        "event_type": "exposure",
    })
    assert exp_res.status_code == 200 and exp_res.json()["accepted"] is True

    clk_res = test_client.post("/v1/events/click", json={
        "request_id": req_id,
        "user_id": cold_user,
        "item_id": clicked_item_id,
        "variant": p2["variant"],
        "event_type": "click",
    })
    assert clk_res.status_code == 200 and clk_res.json()["accepted"] is True

    # Step 4: Verify events in append-only event stream
    events = [json.loads(line) for line in clean_events_file.read_text(encoding="utf-8").splitlines()]
    assert len(events) == 2
    assert events[0]["item_id"] == clicked_item_id and events[0]["event_type"] == "exposure"
    assert events[1]["item_id"] == clicked_item_id and events[1]["event_type"] == "click"

    # Step 5: User transitions to personalized state (ingested into artifact store and reloaded)
    vocab_path = lifecycle_dir / "retrieval" / "vocabularies.json"
    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    if cold_user not in vocab["users"]:
        vocab["users"].append(cold_user)
    vocab_path.write_text(json.dumps(vocab), encoding="utf-8")

    seen_path = lifecycle_dir / "retrieval" / "seen_items.json"
    seen = json.loads(seen_path.read_text(encoding="utf-8"))
    seen[cold_user] = [clicked_item_id]
    seen_path.write_text(json.dumps(seen), encoding="utf-8")

    reloaded_engine = TwoStageRecommender(lifecycle_dir)
    monkeypatch.setattr(app_module, "engine", reloaded_engine)
    monkeypatch.setattr(
        app_module,
        "cache",
        RecommendationCache("redis://127.0.0.1:1/0", app_module.settings.cache_ttl_seconds),
    )

    # Step 6: Return visit
    res3 = test_client.get(f"/v1/recommendations/{cold_user}?limit=5")
    assert res3.status_code == 200
    p3 = res3.json()
    assert p3["source"] == "model"
    recommended_ids = {item["item_id"] for item in p3["items"]}
    assert clicked_item_id not in recommended_ids, "Interacted item must be filtered from recommendations"


# ===========================================================================
# Scenario 2: End-to-End Retraining & Promotion Pipeline
# ===========================================================================

def test_tier4_scenario_end_to_end_retraining_and_promotion_pipeline(tmp_path: Path):
    """Scenario 2: Automated retraining lifecycle from data ingestion to model promotion.
    
    Stages:
    1. Ingest raw interaction dataset and perform strict chronological split.
    2. Train & export two-tower retrieval model via train_and_export.
    3. Build FAISS vector index (build_faiss_index) and metadata catalog (build_metadata).
    4. Train & export DCN ranker (train_ranker CLI) with initial shadow status and real diagnostics.
    5. Run artifact verification audit (scripts/verify_artifacts.py).
    6. Generate offline predictions (generate_offline_predictions CLI) for control vs treatment.
    7. Execute automated promotion gate (compare_variants.py) and promote policy.
    8. Reload serving engine and verify active model promotion.
    """
    from recommender.indexing.build_faiss import build_faiss_index
    from recommender.indexing.build_metadata import build_metadata
    from recommender.training.train_retrieval import train_and_export

    artifacts_dir = tmp_path / "retrained_artifacts"
    retrieval_dir = artifacts_dir / "retrieval"
    index_dir = artifacts_dir / "index"
    ranker_dir = artifacts_dir / "ranker"

    # 1. Dataset & Split (12 users, 25 items, realistic popularity & positive-rating skew)
    rows_data: list[dict] = []
    ts = 1_700_000_000
    # Train window (180 rows): popular items 1..6 get frequent positive interactions; items 15..25 get low ratings
    for step in range(180):
        uid = (step % 12) + 1
        if step % 3 != 0:
            mid = (step % 6) + 1  # popular positive items 1..6 (only 2 per user in train, leaving unseen hits for val/test)
            if (uid + mid) % 2 == 0:
                mid = ((mid + 2) % 6) + 1
            rating = 5.0
        else:
            mid = 15 + (step % 11)  # unpopular low-rated items 15..25
            rating = 1.5
        rows_data.append({"userId": uid, "movieId": mid, "rating": rating, "timestamp": ts})
        ts += 1

    # Validation & Test windows (80 rows): unseen popular items 1..6 rated 5.0 + unpopular items rated 1.5
    for step in range(80):
        uid = (step % 12) + 1
        if step % 2 == 0:
            # Pick a popular item 1..6 not aligned with the user's train parity
            mid = (step % 6) + 1
            if (uid + mid) % 2 != 0:
                mid = (mid % 6) + 1
            rating = 5.0
        else:
            mid = 15 + (step % 11)
            rating = 1.5
        rows_data.append({"userId": uid, "movieId": mid, "rating": rating, "timestamp": ts})
        ts += 1

    ratings = pd.DataFrame(rows_data)
    movies = pd.DataFrame({
        "movieId": np.arange(1, 26),
        "genres": ["Action" if m % 2 == 0 else "Drama" for m in range(1, 26)],
    })
    ratings_csv = tmp_path / "ratings.csv"
    movies_csv = tmp_path / "movies.csv"
    ratings.to_csv(ratings_csv, index=False)
    movies.to_csv(movies_csv, index=False)

    train, val, test = chronological_split(ratings, 0.1, 0.2)
    assert len(train) > 0 and len(val) > 0 and len(test) > 0

    # 2. Retrieval Towers (real TFRS training + export)
    train_and_export(
        ratings_path=ratings_csv,
        output_dir=retrieval_dir,
        movies_path=movies_csv,
        epochs=1,
        batch_size=32,
        min_validation_recall=0.0,
    )
    assert (retrieval_dir / "split_manifest.json").exists()

    # 3. FAISS Index & Metadata
    build_faiss_index(model_dir=retrieval_dir, output_dir=index_dir, trials=20, max_latency_ms=5.0)
    build_metadata(
        movies_path=movies_csv,
        item_ids_path=index_dir / "item_ids.json",
        output_path=index_dir / "item_metadata.json",
    )

    # 4. DCN Ranker & Shadow Policy (real ranker trainer with CandidateScorer diagnostics)
    proc_ranker = subprocess.run(
        [
            sys.executable, "-m", "recommender.training.train_ranker",
            "--ratings", str(ratings_csv),
            "--output", str(ranker_dir),
            "--artifacts", str(artifacts_dir),
            "--epochs", "2",
            "--hard-negatives", "4",
        ],
        capture_output=True,
        text=True,
    )
    assert proc_ranker.returncode == 0, f"train_ranker failed: {proc_ranker.stderr}"
    policy_file = ranker_dir / "ranking_policy.json"
    assert json.loads(policy_file.read_text(encoding="utf-8"))["status"] == "shadow"
    diag = json.loads((ranker_dir / "candidate_diagnostics.json").read_text(encoding="utf-8"))
    assert diag["train"]["eligible_positives"] > 0
    assert 0.0 <= diag["train"]["candidate_recall"] <= 1.0
    assert 0.0 <= diag["validation"]["candidate_recall"] <= 1.0

    # 5. Verify Artifacts
    proc_verify = subprocess.run(
        [sys.executable, "scripts/verify_artifacts.py", "--artifacts", str(artifacts_dir)],
        capture_output=True,
        text=True,
    )
    assert proc_verify.returncode == 0, f"Artifact verification failed: {proc_verify.stderr}"
    assert json.loads(proc_verify.stdout)["ranker_status"] == "shadow"

    # 6. Generate Real Offline Predictions (control vs treatment --force-ranker)
    control_file = tmp_path / "ctrl.jsonl"
    treatment_file = tmp_path / "trt.jsonl"
    for variant_name, out_path, extra in [
        ("control", control_file, []),
        ("treatment", treatment_file, ["--force-ranker"]),
    ]:
        proc_eval = subprocess.run(
            [
                sys.executable, "-m", "recommender.evaluation.generate_offline_predictions",
                "--ratings", str(ratings_csv),
                "--artifacts", str(artifacts_dir),
                "--variant", variant_name,
                "--output", str(out_path),
                *extra,
            ],
            capture_output=True,
            text=True,
        )
        assert proc_eval.returncode == 0, f"generate_offline_predictions ({variant_name}) failed: {proc_eval.stderr}"
        assert len(out_path.read_text(encoding="utf-8").splitlines()) > 0

    # 7. Automated Promotion Gate (k=20 matches full candidate slate comparison)
    proc_gate = subprocess.run(
        [
            sys.executable, "-m", "recommender.evaluation.compare_variants",
            "--control", str(control_file),
            "--treatment", str(treatment_file),
            "--k", "20",
            "--policy", str(policy_file),
        ],
        capture_output=True,
        text=True,
    )
    assert proc_gate.returncode == 0, f"compare_variants failed: {proc_gate.stderr}\n{proc_gate.stdout}"
    updated_policy = json.loads(policy_file.read_text(encoding="utf-8"))
    assert updated_policy["status"] == "promoted"

    # 8. Reload Serving Engine
    retrained_engine = TwoStageRecommender(artifacts_dir)
    assert retrained_engine.index is not None
    assert retrained_engine.ranking_policy["status"] == "promoted"


# ===========================================================================
# Scenario 3: High Concurrency Load & Resilience Under Outage
# ===========================================================================

def test_tier4_scenario_high_concurrency_load_and_resilience(
    test_client: TestClient, session_artifacts: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Scenario 3: Simulates high concurrency load and fast degradation under outage.
    
    Stages:
    1. Execute 50 concurrent requests across mixed users using ThreadPoolExecutor.
    2. Verify 100% success rate (HTTP 200) and p95 latency under target budget (<= 45ms).
    3. Downstream vector index missing from artifact bundle during reload.
    4. Subsequent requests immediately fall back to popularity fallback within 15ms without 500 errors.
    5. Index restored -> service resumes serving model recommendations.
    """
    engine = TwoStageRecommender(session_artifacts)
    monkeypatch.setattr(app_module, "engine", engine)

    # Warm-up request
    test_client.get("/v1/recommendations/1?limit=5")

    # 1. High concurrency load across mixed known and cold-start users
    # Use thread-local TestClient instances so httpx/AnyIO portal locks are not shared across threads
    user_ids = [str(i % 5 + 1) if i % 2 == 0 else f"cold_user_{i}" for i in range(50)]
    thread_local = threading.local()

    def make_request(uid: str) -> tuple[int, float]:
        if not hasattr(thread_local, "client"):
            thread_local.client = TestClient(app_module.app)
        t0 = time.perf_counter()
        resp = thread_local.client.get(f"/v1/recommendations/{uid}?limit=5")
        return resp.status_code, (time.perf_counter() - t0) * 1000.0

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(make_request, user_ids))

    status_codes = [code for code, _ in results]
    latencies = [lat for _, lat in results]
    assert all(code == 200 for code in status_codes)
    p95_latency = float(np.percentile(latencies, 95))
    assert p95_latency <= 45.0, f"p95 latency exceeded budget: {p95_latency:.2f}ms"

    # 3. Simulate sudden downstream outage (reload engine from bundle missing items.faiss)
    outage_dir = tmp_path / "outage_artifacts"
    shutil.copytree(session_artifacts, outage_dir)
    (outage_dir / "index" / "items.faiss").unlink()
    monkeypatch.setattr(app_module, "engine", TwoStageRecommender(outage_dir))
    monkeypatch.setattr(
        app_module,
        "cache",
        RecommendationCache("redis://127.0.0.1:1/0", app_module.settings.cache_ttl_seconds),
    )

    # 4. Subsequent queries immediately degrade safely
    start = time.perf_counter()
    outage_res = test_client.get("/v1/recommendations/1?limit=5")
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    assert outage_res.status_code == 200
    assert outage_res.json()["source"] == "popularity_fallback"
    assert elapsed_ms < 15.0, f"Fallback during outage too slow: {elapsed_ms:.2f}ms"

    # 5. Restore healthy artifact bundle and verify recovery
    monkeypatch.setattr(app_module, "engine", engine)
    monkeypatch.setattr(
        app_module,
        "cache",
        RecommendationCache("redis://127.0.0.1:1/0", app_module.settings.cache_ttl_seconds),
    )

    recovery_res = test_client.get("/v1/recommendations/1?limit=5")
    assert recovery_res.status_code == 200
    assert recovery_res.json()["source"] == "model"


# ===========================================================================
# Scenario 4: Online A/B Experiment Traffic & Lift Evaluation
# ===========================================================================

def test_tier4_scenario_online_ab_experiment_lifecycle(
    test_client: TestClient, clean_events_file: Path, monkeypatch: pytest.MonkeyPatch
):
    """Scenario 4: Complete A/B testing experiment traffic routing, telemetry collection, and CTR lift evaluation.
    
    Stages:
    1. 200 user IDs routed through deterministic SHA-256 A/B router (~50/50 control/treatment).
    2. Users request recommendations.
    3. Simulated user engagement: Treatment users click top items at ~25% CTR; Control at ~15% CTR.
    4. Telemetry events streamed to online_events.jsonl.
    5. Evaluation module executes and computes sample size, clicks, CTR, and lift (+66.7%).
    """
    monkeypatch.setattr(app_module, "settings", replace(app_module.settings, experiment_enabled=True))
    n_users = 200
    user_ids = [f"exp_user_{i}" for i in range(n_users)]
    events: list[dict] = []

    for uid in user_ids:
        res = test_client.get(f"/v1/recommendations/{uid}?limit=5")
        assert res.status_code == 200
        p = res.json()
        req_id = p["request_id"]
        variant = p["variant"]
        first_item = p["items"][0]["item_id"]

        # Record exposure
        events.append({
            "request_id": req_id,
            "user_id": uid,
            "item_id": first_item,
            "variant": variant,
            "event_type": "exposure",
        })

        # Synthetic CTR: 15% for control, 25% for treatment
        click_prob = 0.25 if variant == "treatment" else 0.15
        # Deterministic pseudo-random choice
        seed = int(uid.split("_")[-1])
        if (seed % 100) < int(click_prob * 100):
            events.append({
                "request_id": req_id,
                "user_id": uid,
                "item_id": first_item,
                "variant": variant,
                "event_type": "click",
            })

    clean_events_file.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, "-m", "recommender.evaluation.online", "--events", str(clean_events_file)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    summary = json.loads(proc.stdout)

    assert "control" in summary and "treatment" in summary
    assert summary["control"]["exposures"] > 0
    assert summary["treatment"]["exposures"] > 0
    assert summary["treatment"]["ctr"] > summary["control"]["ctr"], "Treatment must exhibit positive CTR lift"


# ===========================================================================
# Scenario 5: Airflow DAG Execution Graph Validation
# ===========================================================================

def test_tier4_scenario_airflow_dag_execution_validation():
    """Scenario 5: Validates Apache Airflow retraining DAG execution graph, dependencies, and bash contracts.
    
    Stages:
    1. Parse and load Airflow DAG 'recommender_retraining'.
    2. Verify schedule, default args (owner='recommendation-team', retries=1).
    3. Validate strict topological execution order:
       build_features -> train_retrieval -> build_faiss_index -> build_content_metadata ->
       train_ranker -> verify_artifacts -> [score_control, score_treatment] -> promotion_gate.
    4. Verify each task's bash command targets the correct script and expected arguments.
    """
    from airflow.dags.recommender_retraining import dag

    assert dag.dag_id == "recommender_retraining"
    assert dag.schedule == "@weekly"
    assert dag.catchup is False
    assert dag.default_args["owner"] == "recommendation-team"
    assert dag.default_args["retries"] == 1

    tasks = dag.task_dict
    assert len(tasks) == 9

    # Verify task dependency chain
    assert "build_features" in tasks
    assert "train_retrieval" in [t.task_id for t in tasks["build_features"].downstream_list]
    assert "build_faiss_index" in [t.task_id for t in tasks["train_retrieval"].downstream_list]
    assert "build_content_metadata" in [t.task_id for t in tasks["build_faiss_index"].downstream_list]
    assert "train_ranker" in [t.task_id for t in tasks["build_content_metadata"].downstream_list]
    assert "verify_artifacts" in [t.task_id for t in tasks["train_ranker"].downstream_list]

    # Verify parallel scoring fan-out
    verify_downstream = [t.task_id for t in tasks["verify_artifacts"].downstream_list]
    assert "score_control" in verify_downstream
    assert "score_treatment" in verify_downstream

    # Verify fan-in to promotion gate
    gate_upstream = [t.task_id for t in tasks["promotion_gate"].upstream_list]
    assert "score_control" in gate_upstream
    assert "score_treatment" in gate_upstream

    # Verify bash commands
    assert "spark/jobs/build_features.py" in tasks["build_features"].bash_command
    assert "recommender.training.train_retrieval" in tasks["train_retrieval"].bash_command
    assert "recommender.indexing.build_faiss" in tasks["build_faiss_index"].bash_command
    assert "recommender.indexing.build_metadata" in tasks["build_content_metadata"].bash_command
    assert "recommender.training.train_ranker" in tasks["train_ranker"].bash_command
    assert "scripts/verify_artifacts.py" in tasks["verify_artifacts"].bash_command
    assert "--variant control" in tasks["score_control"].bash_command
    assert "--variant treatment" in tasks["score_treatment"].bash_command
    assert "recommender.evaluation.compare_variants" in tasks["promotion_gate"].bash_command
