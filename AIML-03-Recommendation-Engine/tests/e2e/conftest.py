"""Shared fixtures and infrastructure shims for 4-tier E2E test suite."""
from __future__ import annotations

import json
import math
import os
import sys
import types
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

# Ensure TF compatibility
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

# ---------------------------------------------------------------------------
# Airflow Environment Shim (enables hermetic DAG inspection without Airflow daemon)
# ---------------------------------------------------------------------------
def _setup_airflow_shim():
    try:
        from airflow import DAG  # type: ignore # noqa: F401
    except (ImportError, Exception):
        class BaseOperator:
            def __init__(self, task_id: str, bash_command: str = "", **kwargs: Any):
                self.task_id = task_id
                self.bash_command = bash_command
                self.upstream_list: list[BaseOperator] = []
                self.downstream_list: list[BaseOperator] = []
                for k, v in kwargs.items():
                    setattr(self, k, v)

            def __rshift__(self, other: Any) -> Any:
                others = other if isinstance(other, list) else [other]
                for o in others:
                    if o not in self.downstream_list:
                        self.downstream_list.append(o)
                    if self not in o.upstream_list:
                        o.upstream_list.append(self)
                return other

            def __rrshift__(self, other: Any) -> Any:
                others = other if isinstance(other, list) else [other]
                for o in others:
                    o.__rshift__(self)
                return self

        class MockDAG:
            _current_dag: MockDAG | None = None

            def __init__(self, dag_id: str, **kwargs: Any):
                self.dag_id = dag_id
                self.tasks: list[BaseOperator] = []
                self.task_dict: dict[str, BaseOperator] = {}
                for k, v in kwargs.items():
                    setattr(self, k, v)

            def __enter__(self) -> MockDAG:
                MockDAG._current_dag = self
                return self

            def __exit__(self, *args: Any) -> None:
                MockDAG._current_dag = None

            def add_task(self, task: BaseOperator) -> None:
                self.tasks.append(task)
                self.task_dict[task.task_id] = task

        class MockBashOperator(BaseOperator):
            def __init__(self, task_id: str, bash_command: str = "", **kwargs: Any):
                super().__init__(task_id, bash_command=bash_command, **kwargs)
                if MockDAG._current_dag is not None:
                    MockDAG._current_dag.add_task(self)

        airflow_mod = types.ModuleType("airflow")
        repo_root = Path(__file__).resolve().parents[2]
        airflow_mod.__path__ = [str(repo_root / "airflow")]
        airflow_mod.DAG = MockDAG

        operators_mod = types.ModuleType("airflow.operators")
        bash_mod = types.ModuleType("airflow.operators.bash")
        bash_mod.BashOperator = MockBashOperator
        operators_mod.bash = bash_mod
        airflow_mod.operators = operators_mod

        sys.modules["airflow"] = airflow_mod
        sys.modules["airflow.operators"] = operators_mod
        sys.modules["airflow.operators.bash"] = bash_mod

_setup_airflow_shim()

from recommender.service.app import app
import recommender.service.app as app_module
from recommender.service.cache import RecommendationCache
from recommender.service.recommender import TwoStageRecommender
from recommender.models.retrieval import UserTower, ItemTower
from recommender.models.ranker import build_dcn
from recommender.serving_artifacts import export_tower, export_ranker
from recommender.ranking_features import FeatureState, serving_stats


# ---------------------------------------------------------------------------
# Pytest Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture
def clean_events_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Patches app EVENT_FILE to a temporary path to avoid polluting events directory."""
    temp_event_file = tmp_path / "online_events.jsonl"
    monkeypatch.setattr(app_module, "EVENT_FILE", temp_event_file)
    return temp_event_file


def _reset_session_and_telemetry_state() -> None:
    """Clears global in-session click state and drains any global telemetry buffer."""
    if hasattr(app_module, "_session_clicks"):
        clicks_lock = getattr(app_module, "_session_clicks_lock", None)
        if clicks_lock is not None:
            with clicks_lock:
                app_module._session_clicks.clear()
        else:
            app_module._session_clicks.clear()

    for attr in ("telemetry_buffer", "_telemetry_buffer"):
        buf = getattr(app_module, attr, None)
        if buf is not None:
            if hasattr(buf, "clear"):
                buf.clear()
            elif hasattr(buf, "flush"):
                buf.flush()

    try:
        import recommender.service.telemetry as tel_mod
        for attr in ("telemetry_buffer", "_telemetry_buffer"):
            buf = getattr(tel_mod, attr, None)
            if buf is not None:
                if hasattr(buf, "clear"):
                    buf.clear()
                elif hasattr(buf, "flush"):
                    buf.flush()
    except ImportError:
        pass


@pytest.fixture
def test_client(clean_events_file: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """Provides a fresh FastAPI TestClient with patched event logging and isolated in-memory cache."""
    monkeypatch.setattr(
        app_module,
        "cache",
        RecommendationCache("redis://127.0.0.1:1/0", app_module.settings.cache_ttl_seconds),
    )
    _reset_session_and_telemetry_state()
    try:
        yield TestClient(app)
    finally:
        _reset_session_and_telemetry_state()


@pytest.fixture
def local_ttl_cache() -> RecommendationCache:
    """Returns a standalone in-process TTL recommendation cache with unreachable Redis URL."""
    return RecommendationCache("redis://127.0.0.1:1/0", ttl_seconds=300)


@pytest.fixture
def demo_ratings_df() -> pd.DataFrame:
    """Loads demo ratings dataset or generates deterministic equivalent."""
    path = Path("data/raw/demo_ratings.csv")
    if path.exists():
        return pd.read_csv(path)
    rows = 400
    users = np.tile(np.arange(1, 21), 20)
    return pd.DataFrame({
        "userId": users,
        "movieId": np.random.default_rng(7).integers(1, 51, rows),
        "rating": np.random.default_rng(7).choice([1.0, 2.0, 3.0, 4.0, 5.0], rows),
        "timestamp": np.arange(1_700_000_000, 1_700_000_000 + rows),
    })


@pytest.fixture
def demo_movies_df() -> pd.DataFrame:
    """Loads demo movies dataset or generates deterministic equivalent."""
    path = Path("data/raw/demo_movies.csv")
    if path.exists():
        return pd.read_csv(path)
    genres = ["Action", "Comedy", "Drama", "Sci-Fi", "Thriller"]
    return pd.DataFrame({
        "movieId": np.arange(1, 51),
        "title": [f"Movie {i}" for i in range(1, 51)],
        "genres": [genres[(i - 1) % len(genres)] for i in range(1, 51)],
    })


@pytest.fixture(scope="session")
def session_artifacts(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Constructs a minimal, fully-functional SavedModel & FAISS artifact bundle.
    
    This session-scoped fixture generates real user and item SavedModels, FAISS IndexFlatIP,
    and ranking artifacts adhering strictly to verify_artifacts.py and TwoStageRecommender.
    """
    import faiss
    import tensorflow as tf

    artifacts = tmp_path_factory.mktemp("artifacts")
    retrieval_dir = artifacts / "retrieval"
    index_dir = artifacts / "index"
    ranker_dir = artifacts / "ranker"

    users = [str(i) for i in range(1, 21)]
    items = [str(i) for i in range(1, 51)]
    genres = {item: ["Action", "Comedy", "Drama"][(int(item) - 1) % 3] for item in items}

    # 1. User & Item Towers
    user_tower = UserTower(users)
    item_tower = ItemTower(items, genres)
    retrieval_dir.mkdir(parents=True, exist_ok=True)
    export_tower(user_tower, retrieval_dir / "user_tower")
    export_tower(item_tower, retrieval_dir / "item_tower")

    (retrieval_dir / "vocabularies.json").write_text(json.dumps({"users": users, "items": items, "genres": genres}))
    seen_items = {u: [str((int(u) * 2) % 50 + 1)] for u in users}
    (retrieval_dir / "seen_items.json").write_text(json.dumps(seen_items))
    (retrieval_dir / "split_manifest.json").write_text(json.dumps({
        "train_end_timestamp": 1700002800,
        "validation_end_timestamp": 1700003200,
        "test_start_timestamp": 1700003201,
        "train_interactions": 2800,
        "validation_interactions": 400,
        "test_interactions": 800,
    }))

    # 2. FAISS Index & Metadata
    index_dir.mkdir(parents=True, exist_ok=True)
    item_model = tf.saved_model.load(str(retrieval_dir / "item_tower"))
    fn = item_model.signatures["serve"]
    embeddings = fn(tf.constant(items))["embedding"].numpy().astype("float32")

    index = faiss.IndexFlatIP(64)
    index.add(embeddings)
    faiss.write_index(index, str(index_dir / "items.faiss"))
    (index_dir / "item_ids.json").write_text(json.dumps(items))
    np.save(index_dir / "item_embeddings.npy", embeddings)

    metadata_rows = [
        {"movieId": item, "categories": [genres[item]]}
        for item in items
    ]
    (index_dir / "item_metadata.json").write_text(json.dumps(metadata_rows))

    # 3. DCN Ranker & Policy
    ranker_dir.mkdir(parents=True, exist_ok=True)
    dcn = build_dcn(4)
    export_ranker(dcn, 4, ranker_dir / "dcn_ranker")

    state = FeatureState(
        user_counts={u: 5 for u in users},
        item_counts={i: 10 for i in items},
        item_last_timestamp={i: 1700002000.0 for i in items},
    )
    (ranker_dir / "feature_stats.json").write_text(json.dumps(serving_stats(state, 1700002800.0)))
    (ranker_dir / "feature_schema.json").write_text(json.dumps({
        "features": ["user_history_log", "item_popularity_log", "item_recency_decay", "retrieval_similarity"]
    }))
    from recommender.training.candidate_examples import CandidateScorer, candidate_ranking_examples

    scorer = CandidateScorer(artifacts)
    diag_train_df = pd.DataFrame({
        "userId": ["1", "2", "3", "4"],
        "movieId": ["4", "6", "8", "10"],
        "rating": [5.0, 5.0, 4.5, 4.0],
        "timestamp": [1700000100, 1700000200, 1700000300, 1700000400],
    })
    diag_val_df = pd.DataFrame({
        "userId": ["1", "2"],
        "movieId": ["5", "7"],
        "rating": [5.0, 4.5],
        "timestamp": [1700002900, 1700003000],
    })
    _, _, diag_state, train_diag = candidate_ranking_examples(diag_train_df, scorer, hard_negatives=7)
    _, _, _, val_diag = candidate_ranking_examples(diag_val_df, scorer, hard_negatives=7, state=diag_state)
    (ranker_dir / "candidate_diagnostics.json").write_text(
        json.dumps({"train": train_diag, "validation": val_diag})
    )
    (ranker_dir / "ranking_policy.json").write_text(json.dumps({
        "status": "promoted",
        "reason": "Test suite initialized with verified bundle",
    }))

    return artifacts
