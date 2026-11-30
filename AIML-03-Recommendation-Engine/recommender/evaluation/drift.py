"""Population Stability Index (PSI) and distribution drift observability."""
from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from recommender.contracts import DriftReportContract

DriftStatus = Literal["stable", "moderate_drift", "significant_drift"]


def _to_finite_1d(values: Sequence[float] | np.ndarray | pd.Series, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def population_stability_index(
    expected: Sequence[float] | np.ndarray | pd.Series,
    actual: Sequence[float] | np.ndarray | pd.Series,
    bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """Compute Population Stability Index (PSI) between expected and actual distributions."""
    if bins < 1:
        raise ValueError("bins must be at least 1")
    if not np.isfinite(eps) or eps <= 0.0:
        raise ValueError("eps must be positive and finite")

    exp_arr = _to_finite_1d(expected, "expected")
    act_arr = _to_finite_1d(actual, "actual")

    if float(np.ptp(exp_arr)) == 0.0:
        center = float(exp_arr[0])
        edges = np.array([-np.inf, center - 1e-9, center + 1e-9, np.inf], dtype=np.float64)
    else:
        edges = np.unique(np.quantile(exp_arr, np.linspace(0.0, 1.0, bins + 1)))
        if edges.size <= 2:
            midpoint = float((edges[0] + edges[-1]) / 2.0)
            edges = np.array([-np.inf, midpoint, np.inf], dtype=np.float64)
        else:
            edges = edges.astype(np.float64, copy=True)
            edges[0] = -np.inf
            edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp_arr, bins=edges)
    act_counts, _ = np.histogram(act_arr, bins=edges)

    exp_pct = exp_counts.astype(np.float64) / float(exp_arr.size)
    act_pct = act_counts.astype(np.float64) / float(act_arr.size)

    # Zero-count smoothing that preserves exact 0.0 when expected and actual match.
    exp_safe = np.where(exp_pct == 0.0, eps, exp_pct)
    act_safe = np.where(act_pct == 0.0, eps, act_pct)

    psi = float(np.sum((act_safe - exp_safe) * np.log(act_safe / exp_safe)))
    return max(0.0, psi)


def classify_psi(
    psi_value: float,
    moderate_threshold: float = 0.1,
    significant_threshold: float = 0.25,
) -> DriftStatus:
    """Classify PSI into stable, moderate_drift, or significant_drift."""
    if not np.isfinite(psi_value) or psi_value < 0.0:
        raise ValueError("psi_value must be finite and non-negative")
    if moderate_threshold <= 0.0 or significant_threshold < moderate_threshold:
        raise ValueError("thresholds must satisfy 0 < moderate_threshold <= significant_threshold")
    if psi_value >= significant_threshold:
        return "significant_drift"
    if psi_value >= moderate_threshold:
        return "moderate_drift"
    return "stable"


def distribution_summary(values: Sequence[float] | np.ndarray | pd.Series) -> dict[str, float]:
    """Return descriptive statistics for a numeric distribution."""
    arr = _to_finite_1d(values, "values")
    return {
        "count": float(arr.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(np.max(arr)),
    }


def _normalize_feature_table(
    features: Mapping[str, Sequence[float] | np.ndarray] | pd.DataFrame,
    name: str,
) -> dict[str, np.ndarray]:
    if isinstance(features, pd.DataFrame):
        if features.empty or len(features.columns) == 0:
            raise ValueError(f"{name} DataFrame must be non-empty")
        return {str(col): _to_finite_1d(features[col].to_numpy(), f"{name}.{col}") for col in features.columns}
    if not isinstance(features, Mapping) or not features:
        raise ValueError(f"{name} must be a non-empty mapping or DataFrame")
    return {str(col): _to_finite_1d(vals, f"{name}.{col}") for col, vals in features.items()}


def evaluate_feature_drift(
    reference_features: Mapping[str, Sequence[float] | np.ndarray] | pd.DataFrame,
    current_features: Mapping[str, Sequence[float] | np.ndarray] | pd.DataFrame,
    *,
    bins: int = 10,
    eps: float = 1e-6,
    moderate_threshold: float = 0.1,
    significant_threshold: float = 0.25,
) -> dict[str, Any]:
    """Compute per-feature PSI, summary stats, and overall drift classification."""
    ref_map = _normalize_feature_table(reference_features, "reference_features")
    cur_map = _normalize_feature_table(current_features, "current_features")

    missing_in_current = sorted(set(ref_map.keys()) - set(cur_map.keys()))
    if missing_in_current:
        raise ValueError(f"current_features missing reference feature(s): {', '.join(missing_in_current)}")

    feature_reports: dict[str, dict[str, Any]] = {}
    for feature_name, ref_vals in ref_map.items():
        cur_vals = cur_map[feature_name]
        psi_val = population_stability_index(ref_vals, cur_vals, bins=bins, eps=eps)
        status = classify_psi(
            psi_val,
            moderate_threshold=moderate_threshold,
            significant_threshold=significant_threshold,
        )
        feature_reports[feature_name] = {
            "psi": psi_val,
            "status": status,
            "reference": distribution_summary(ref_vals),
            "current": distribution_summary(cur_vals),
        }

    max_psi = max(entry["psi"] for entry in feature_reports.values())
    overall_status = classify_psi(
        max_psi,
        moderate_threshold=moderate_threshold,
        significant_threshold=significant_threshold,
    )
    drifted_features = [name for name, entry in feature_reports.items() if entry["status"] != "stable"]
    significant_features = [
        name for name, entry in feature_reports.items() if entry["status"] == "significant_drift"
    ]

    report = DriftReportContract(
        bins=bins,
        moderate_threshold=moderate_threshold,
        significant_threshold=significant_threshold,
        max_psi=max_psi,
        overall_status=overall_status,
        drift_detected=max_psi >= significant_threshold,
        drifted_features=drifted_features,
        significant_features=significant_features,
        features=feature_reports,
    )
    return report.model_dump()


def evaluate_prediction_drift(
    reference_scores: Sequence[float] | np.ndarray | pd.Series,
    current_scores: Sequence[float] | np.ndarray | pd.Series,
    *,
    bins: int = 10,
    eps: float = 1e-6,
    moderate_threshold: float = 0.1,
    significant_threshold: float = 0.25,
) -> dict[str, Any]:
    """Evaluate PSI drift on prediction score distributions."""
    return evaluate_feature_drift(
        {"prediction_score": _to_finite_1d(reference_scores, "reference_scores")},
        {"prediction_score": _to_finite_1d(current_scores, "current_scores")},
        bins=bins,
        eps=eps,
        moderate_threshold=moderate_threshold,
        significant_threshold=significant_threshold,
    )


def _load_distribution_file(path: Path) -> dict[str, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(f"Distribution file not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not rows:
            raise ValueError(f"No rows found in {path}")
        scores: list[float] = []
        for row in rows:
            if isinstance(row, dict) and "scores" in row and isinstance(row["scores"], list):
                scores.extend(float(s) for s in row["scores"])
            elif isinstance(row, dict) and "score" in row:
                scores.append(float(row["score"]))
        if not scores:
            raise ValueError(f"No numeric scores found in {path}")
        return {"prediction_score": np.asarray(scores, dtype=np.float64)}
    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            return {"prediction_score": _to_finite_1d(payload, str(path))}
        if isinstance(payload, Mapping):
            return _normalize_feature_table(payload, str(path))
        raise ValueError(f"Unsupported JSON payload in {path}")
    if suffix == ".csv":
        df = pd.read_csv(path).select_dtypes(include=[np.number])
        return _normalize_feature_table(df, str(path))
    if suffix == ".parquet":
        df = pd.read_parquet(path).select_dtypes(include=[np.number])
        return _normalize_feature_table(df, str(path))
    raise ValueError(f"Unsupported file format for drift inspection: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute PSI feature and prediction drift report")
    parser.add_argument("--reference", type=Path, required=True, help="Reference distribution file (.jsonl/.json/.csv/.parquet)")
    parser.add_argument("--current", type=Path, required=True, help="Current distribution file (.jsonl/.json/.csv/.parquet)")
    parser.add_argument("--bins", type=int, default=10)
    parser.add_argument("--moderate-threshold", type=float, default=0.1)
    parser.add_argument("--threshold", type=float, default=0.25, help="Significant PSI drift threshold")
    parser.add_argument("--fail-on-drift", action="store_true", help="Exit non-zero if max PSI >= threshold")
    args = parser.parse_args()

    ref_table = _load_distribution_file(args.reference)
    cur_table = _load_distribution_file(args.current)
    report = evaluate_feature_drift(
        ref_table,
        cur_table,
        bins=args.bins,
        moderate_threshold=args.moderate_threshold,
        significant_threshold=args.threshold,
    )
    report["reference_path"] = str(args.reference)
    report["current_path"] = str(args.current)
    print(json.dumps(report, indent=2))
    if args.fail_on_drift and report["max_psi"] >= args.threshold:
        raise SystemExit(
            f"Drift threshold exceeded: max_psi={report['max_psi']:.4f} >= {args.threshold}"
        )


if __name__ == "__main__":
    main()
