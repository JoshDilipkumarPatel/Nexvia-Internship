import json
from pathlib import Path
import subprocess
import sys

import pytest

from recommender.evaluation.compare_variants import evaluate


def test_evaluate_reads_chronological_prediction_rows(tmp_path: Path):
    predictions = tmp_path / "predictions.jsonl"
    predictions.write_text(json.dumps({"recommended": ["a", "b"], "relevant": ["a"]}) + "\n")
    scores = evaluate(predictions, 2)
    assert scores == {"users": 1, "recall@2": 1.0, "ndcg@2": 1.0}


def test_evaluate_rejects_empty_prediction_file(tmp_path: Path):
    predictions = tmp_path / "empty.jsonl"
    predictions.write_text("")
    with pytest.raises(ValueError, match="No predictions"):
        evaluate(predictions, 20)


def _write_gate_fixtures(tmp_path: Path) -> dict[str, Path]:
    control = tmp_path / "control.jsonl"
    treatment = tmp_path / "treatment.jsonl"
    ranker_metrics = tmp_path / "ranker_metrics.json"
    retrieval_metrics = tmp_path / "retrieval_metrics.json"
    latency_report = tmp_path / "latency.json"
    policy = tmp_path / "ranking_policy.json"

    control.write_text(
        json.dumps({"recommended": ["2", "1"], "relevant": ["1"], "scores": [0.7, 0.3]}) + "\n",
        encoding="utf-8",
    )
    treatment.write_text(
        json.dumps({"recommended": ["1", "2"], "relevant": ["1"], "scores": [0.9, 0.1]}) + "\n",
        encoding="utf-8",
    )
    ranker_metrics.write_text(
        json.dumps({"val_auc": 0.91, "val_ece": 0.01}),
        encoding="utf-8",
    )
    retrieval_metrics.write_text(
        json.dumps({"retrieval_recall_at_100": 0.85}),
        encoding="utf-8",
    )
    latency_report.write_text(
        json.dumps({"p95_ms": 12.5}),
        encoding="utf-8",
    )
    policy.write_text(json.dumps({"status": "shadow"}), encoding="utf-8")
    return {
        "control": control,
        "treatment": treatment,
        "ranker_metrics": ranker_metrics,
        "retrieval_metrics": retrieval_metrics,
        "latency_report": latency_report,
        "policy": policy,
    }


def test_promotion_gate_passes_all_r6_thresholds_and_promotes_policy(tmp_path: Path):
    fx = _write_gate_fixtures(tmp_path)
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "recommender.evaluation.compare_variants",
            "--control",
            str(fx["control"]),
            "--treatment",
            str(fx["treatment"]),
            "--k",
            "2",
            "--min-recall",
            "0.90",
            "--min-ndcg",
            "0.90",
            "--metrics",
            str(fx["ranker_metrics"]),
            "--min-auc",
            "0.72",
            "--max-ece",
            "0.05",
            "--retrieval-metrics",
            str(fx["retrieval_metrics"]),
            "--min-retrieval-recall",
            "0.40",
            "--latency-report",
            str(fx["latency_report"]),
            "--max-p95-latency-ms",
            "45.0",
            "--policy",
            str(fx["policy"]),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    assert report["promotion_passed"] is True
    assert report["p95_latency_ms"] == 12.5
    assert all(check["passed"] for check in report["gate_checks"].values())

    policy = json.loads(fx["policy"].read_text(encoding="utf-8"))
    assert policy["status"] == "promoted"
    assert "gate_checks" in policy


@pytest.mark.parametrize(
    "extra_args,failed_gate",
    [
        (["--min-ndcg", "1.01"], "min_ndcg"),
        (["--min-recall", "1.01"], "min_recall"),
        (["--min-auc", "0.95"], "min_auc"),
        (["--max-ece", "0.005"], "max_ece"),
        (["--min-retrieval-recall", "0.90"], "min_retrieval_recall"),
        (["--max-p95-latency-ms", "10.0"], "max_p95_latency_ms"),
        (["--p95-latency-ms", "50.0", "--max-p95-latency-ms", "45.0"], "max_p95_latency_ms"),
    ],
)
def test_promotion_gate_blocks_and_preserves_shadow_policy_on_threshold_failure(
    tmp_path: Path, extra_args: list[str], failed_gate: str
):
    fx = _write_gate_fixtures(tmp_path)
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "recommender.evaluation.compare_variants",
            "--control",
            str(fx["control"]),
            "--treatment",
            str(fx["treatment"]),
            "--k",
            "2",
            "--metrics",
            str(fx["ranker_metrics"]),
            "--retrieval-metrics",
            str(fx["retrieval_metrics"]),
            "--latency-report",
            str(fx["latency_report"]),
            "--policy",
            str(fx["policy"]),
            *extra_args,
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "Treatment failed offline promotion gate" in proc.stderr
    report = json.loads(proc.stdout)
    assert report["promotion_passed"] is False
    assert report["gate_checks"][failed_gate]["passed"] is False

    policy = json.loads(fx["policy"].read_text(encoding="utf-8"))
    assert policy["status"] == "shadow"


@pytest.mark.parametrize(
    "flag_name",
    ["--metrics", "--retrieval-metrics", "--latency-report"],
)
def test_promotion_gate_fails_closed_on_missing_explicit_optional_file(
    tmp_path: Path, flag_name: str
):
    fx = _write_gate_fixtures(tmp_path)
    missing_path = tmp_path / "does_not_exist.json"
    args = [
        sys.executable,
        "-m",
        "recommender.evaluation.compare_variants",
        "--control",
        str(fx["control"]),
        "--treatment",
        str(fx["treatment"]),
        "--k",
        "2",
        "--policy",
        str(fx["policy"]),
        flag_name,
        str(missing_path),
    ]
    proc = subprocess.run(args, capture_output=True, text=True)
    assert proc.returncode != 0
    assert "FileNotFoundError" in proc.stderr
    assert flag_name in proc.stderr

    policy = json.loads(fx["policy"].read_text(encoding="utf-8"))
    assert policy["status"] == "shadow"


def test_compare_variants_main_raises_file_not_found_for_missing_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from recommender.evaluation import compare_variants

    fx = _write_gate_fixtures(tmp_path)
    missing_metrics = tmp_path / "missing_metrics.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "compare_variants",
            "--control",
            str(fx["control"]),
            "--treatment",
            str(fx["treatment"]),
            "--metrics",
            str(missing_metrics),
            "--policy",
            str(fx["policy"]),
        ],
    )
    with pytest.raises(FileNotFoundError, match="--metrics"):
        compare_variants.main()

    policy = json.loads(fx["policy"].read_text(encoding="utf-8"))
    assert policy["status"] == "shadow"


@pytest.mark.parametrize("flag_name", ["--metrics", "--retrieval-metrics", "--latency-report"])
@pytest.mark.parametrize("with_thresholds", [False, True])
def test_promotion_gate_rejects_non_dict_optional_json_and_preserves_shadow(
    tmp_path: Path, flag_name: str, with_thresholds: bool
):
    fx = _write_gate_fixtures(tmp_path)
    bad_json = tmp_path / "non_dict.json"
    bad_json.write_text(json.dumps([1, 2, 3]), encoding="utf-8")

    args = [
        sys.executable,
        "-m",
        "recommender.evaluation.compare_variants",
        "--control",
        str(fx["control"]),
        "--treatment",
        str(fx["treatment"]),
        "--k",
        "2",
        "--policy",
        str(fx["policy"]),
        flag_name,
        str(bad_json),
    ]
    if with_thresholds:
        args.extend([
            "--min-auc",
            "0.72",
            "--max-ece",
            "0.05",
            "--min-retrieval-recall",
            "0.40",
            "--max-p95-latency-ms",
            "45.0",
        ])

    proc = subprocess.run(args, capture_output=True, text=True)
    assert proc.returncode != 0
    assert "ValueError" in proc.stderr
    assert flag_name in proc.stderr

    policy = json.loads(fx["policy"].read_text(encoding="utf-8"))
    assert policy["status"] == "shadow"


@pytest.mark.parametrize("flag_name", ["--metrics", "--retrieval-metrics", "--latency-report"])
def test_compare_variants_main_raises_value_error_for_non_dict_optional_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flag_name: str
):
    from recommender.evaluation import compare_variants

    fx = _write_gate_fixtures(tmp_path)
    bad_json = tmp_path / "non_dict_main.json"
    bad_json.write_text(json.dumps([1, 2, 3]), encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "compare_variants",
            "--control",
            str(fx["control"]),
            "--treatment",
            str(fx["treatment"]),
            flag_name,
            str(bad_json),
            "--policy",
            str(fx["policy"]),
        ],
    )
    with pytest.raises(ValueError, match=flag_name):
        compare_variants.main()

    policy = json.loads(fx["policy"].read_text(encoding="utf-8"))
    assert policy["status"] == "shadow"
