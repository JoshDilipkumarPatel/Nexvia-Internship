from __future__ import annotations

import importlib
import py_compile
import sys
import types
from collections import deque
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture
def isolated_airflow_dag(monkeypatch: pytest.MonkeyPatch):
    """Provide an isolated Airflow shim if apache-airflow is unavailable, restoring sys.modules."""
    saved_modules = {
        name: mod
        for name, mod in sys.modules.items()
        if name == "airflow" or name.startswith("airflow.")
    }

    try:
        try:
            from airflow import DAG  # type: ignore  # noqa: F401
        except (ImportError, Exception):
            class ShimOperator:
                def __init__(self, task_id: str, bash_command: str = "", **kwargs: Any) -> None:
                    self.task_id = task_id
                    self.bash_command = bash_command
                    self.upstream_list: list[ShimOperator] = []
                    self.downstream_list: list[ShimOperator] = []
                    for key, val in kwargs.items():
                        setattr(self, key, val)

                def __rshift__(self, other: Any) -> Any:
                    targets = other if isinstance(other, list) else [other]
                    for target in targets:
                        if target not in self.downstream_list:
                            self.downstream_list.append(target)
                        if self not in target.upstream_list:
                            target.upstream_list.append(self)
                    return other

                def __rrshift__(self, other: Any) -> Any:
                    sources = other if isinstance(other, list) else [other]
                    for src in sources:
                        src.__rshift__(self)
                    return self

            class ShimDAG:
                _active: ShimDAG | None = None

                def __init__(self, dag_id: str, **kwargs: Any) -> None:
                    self.dag_id = dag_id
                    self.tasks: list[ShimOperator] = []
                    self.task_dict: dict[str, ShimOperator] = {}
                    for key, val in kwargs.items():
                        setattr(self, key, val)

                def __enter__(self) -> ShimDAG:
                    ShimDAG._active = self
                    return self

                def __exit__(self, *args: Any) -> None:
                    ShimDAG._active = None

                def add_task(self, task: ShimOperator) -> None:
                    self.tasks.append(task)
                    self.task_dict[task.task_id] = task

            class ShimBashOperator(ShimOperator):
                def __init__(self, task_id: str, bash_command: str = "", **kwargs: Any) -> None:
                    super().__init__(task_id, bash_command=bash_command, **kwargs)
                    if ShimDAG._active is not None:
                        ShimDAG._active.add_task(self)

            airflow_mod = types.ModuleType("airflow")
            repo_root = Path(__file__).resolve().parents[1]
            airflow_mod.__path__ = [str(repo_root / "airflow")]
            airflow_mod.DAG = ShimDAG

            operators_mod = types.ModuleType("airflow.operators")
            bash_mod = types.ModuleType("airflow.operators.bash")
            bash_mod.BashOperator = ShimBashOperator
            operators_mod.bash = bash_mod
            airflow_mod.operators = operators_mod

            sys.modules["airflow"] = airflow_mod
            sys.modules["airflow.operators"] = operators_mod
            sys.modules["airflow.operators.bash"] = bash_mod

        sys.modules.pop("airflow.dags", None)
        sys.modules.pop("airflow.dags.recommender_retraining", None)
        dag_mod = importlib.import_module("airflow.dags.recommender_retraining")
        yield dag_mod.dag
    finally:
        for name in list(sys.modules.keys()):
            if name == "airflow" or name.startswith("airflow."):
                sys.modules.pop(name, None)
        sys.modules.update(saved_modules)


def test_airflow_dag_syntax_compiles():
    dag_path = Path("airflow/dags/recommender_retraining.py")
    py_compile.compile(str(dag_path), doraise=True)


def test_airflow_dag_structure_schedule_and_acyclic_topology(isolated_airflow_dag):
    dag = isolated_airflow_dag
    assert dag.dag_id == "recommender_retraining"
    assert dag.schedule == "@weekly"
    assert dag.catchup is False
    assert dag.default_args == {"owner": "recommendation-team", "retries": 1}

    expected_tasks = {
        "build_features",
        "train_retrieval",
        "build_faiss_index",
        "build_content_metadata",
        "train_ranker",
        "verify_artifacts",
        "score_control",
        "score_treatment",
        "promotion_gate",
    }
    assert {t.task_id for t in dag.tasks} == expected_tasks
    assert len(dag.tasks) == 9

    # Topological sort (Kahn's algorithm) to prove DAG has zero cycles
    in_degree = {tid: len(task.upstream_list) for tid, task in dag.task_dict.items()}
    queue = deque([tid for tid, deg in in_degree.items() if deg == 0])
    topo_order: list[str] = []
    while queue:
        curr = queue.popleft()
        topo_order.append(curr)
        for nxt in dag.task_dict[curr].downstream_list:
            in_degree[nxt.task_id] -= 1
            if in_degree[nxt.task_id] == 0:
                queue.append(nxt.task_id)

    assert len(topo_order) == 9
    assert topo_order[0] == "build_features"
    assert topo_order[-1] == "promotion_gate"
    assert topo_order.index("train_ranker") < topo_order.index("verify_artifacts")
    assert topo_order.index("verify_artifacts") < topo_order.index("score_control")
    assert topo_order.index("verify_artifacts") < topo_order.index("score_treatment")


def test_airflow_dag_commands_quote_env_vars_and_enforce_promotion_gates(isolated_airflow_dag):
    tasks = isolated_airflow_dag.task_dict
    for tid in ["build_features", "train_retrieval", "score_control", "score_treatment"]:
        cmd = tasks[tid].bash_command
        assert '"${RATINGS:-data/raw/demo_ratings.csv}"' in cmd

    for tid in ["build_features", "train_retrieval", "build_content_metadata"]:
        cmd = tasks[tid].bash_command
        assert '"${MOVIES:-data/raw/demo_movies.csv}"' in cmd

    ranker_cmd = tasks["train_ranker"].bash_command
    assert "scripts/sync_triton_models.py" in ranker_cmd
    assert "--artifacts artifacts --triton-repo triton/model_repository" in ranker_cmd

    verify_cmd = tasks["verify_artifacts"].bash_command
    assert "--artifacts artifacts" in verify_cmd
    assert "--triton-repo triton/model_repository" in verify_cmd

    gate_cmd = tasks["promotion_gate"].bash_command
    assert "--metrics artifacts/ranker/metrics.json" in gate_cmd
    assert "--min-auc 0.72" in gate_cmd
    assert "--max-ece 0.05" in gate_cmd
    assert "--policy artifacts/ranker/ranking_policy.json" in gate_cmd
