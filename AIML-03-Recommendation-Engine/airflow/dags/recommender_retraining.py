from datetime import datetime
from airflow import DAG
from airflow.operators.bash import BashOperator

DEFAULT_ARGS = {"owner": "recommendation-team", "retries": 1}
RATINGS_ARG = '"${RATINGS:-data/raw/demo_ratings.csv}"'
MOVIES_ARG = '"${MOVIES:-data/raw/demo_movies.csv}"'

with DAG(
    dag_id="recommender_retraining", start_date=datetime(2025, 1, 1), schedule="@weekly",
    catchup=False, default_args=DEFAULT_ARGS, tags=["recommender"],
) as dag:
    features = BashOperator(
        task_id="build_features",
        bash_command=f"spark-submit spark/jobs/build_features.py --ratings {RATINGS_ARG} --movies {MOVIES_ARG} --output data/processed",
    )
    retrieval = BashOperator(
        task_id="train_retrieval",
        bash_command=f"python -m recommender.training.train_retrieval --ratings {RATINGS_ARG} --movies {MOVIES_ARG} --output artifacts/retrieval",
    )
    index = BashOperator(
        task_id="build_faiss_index",
        bash_command="python -m recommender.indexing.build_faiss --model artifacts/retrieval --output artifacts/index",
    )
    metadata = BashOperator(
        task_id="build_content_metadata",
        bash_command=f"python -m recommender.indexing.build_metadata --movies {MOVIES_ARG} --item-ids artifacts/index/item_ids.json --output artifacts/index/item_metadata.json",
    )
    ranker = BashOperator(
        task_id="train_ranker",
        bash_command=(
            f"python -m recommender.training.train_ranker --ratings {RATINGS_ARG} --output artifacts/ranker --artifacts artifacts "
            "&& python scripts/sync_triton_models.py --artifacts artifacts --triton-repo triton/model_repository"
        ),
    )
    verify = BashOperator(
        task_id="verify_artifacts",
        bash_command="python scripts/verify_artifacts.py --artifacts artifacts --triton-repo triton/model_repository",
    )
    control_predictions = BashOperator(
        task_id="score_control",
        bash_command=f"python -m recommender.evaluation.generate_offline_predictions --ratings {RATINGS_ARG} --artifacts artifacts --variant control --output artifacts/eval/control.jsonl",
    )
    treatment_predictions = BashOperator(
        task_id="score_treatment",
        bash_command=f"python -m recommender.evaluation.generate_offline_predictions --ratings {RATINGS_ARG} --artifacts artifacts --variant treatment --force-ranker --output artifacts/eval/treatment.jsonl",
    )
    gate = BashOperator(
        task_id="promotion_gate",
        bash_command=(
            "python -m recommender.evaluation.compare_variants "
            "--control artifacts/eval/control.jsonl "
            "--treatment artifacts/eval/treatment.jsonl "
            "--k 20 "
            "--metrics artifacts/ranker/metrics.json "
            "--retrieval-metrics artifacts/retrieval/metrics.json "
            "--latency-report artifacts/index/latency_benchmark.json "
            "--min-retrieval-recall 0.40 "
            "--min-ndcg 0.35 "
            "--min-auc 0.72 "
            "--max-ece 0.05 "
            "--max-p95-latency-ms 45.0 "
            "--policy artifacts/ranker/ranking_policy.json"
        ),
    )
    features >> retrieval >> index >> metadata >> ranker >> verify
    verify >> [control_predictions, treatment_predictions] >> gate
