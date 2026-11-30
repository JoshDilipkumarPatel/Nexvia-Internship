"""Train a class-weighted XGBoost model and track it in MLflow."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

# Permit the documented `python scripts/train_tabular.py` entry point as well
# as module execution without requiring a package installation first.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, classification_report, precision_recall_curve
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from app.services.features import feature_columns


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    out = df.sort_values(["customer_id", "step"]).copy()
    out["customer_avg_prior"] = out.groupby("customer_id")["amount"].transform(
        lambda s: s.shift().expanding().mean()
    ).fillna(out["amount"])
    out["amount_to_customer_avg"] = out.amount / out.customer_avg_prior.clip(lower=1)
    out["txns_1h"] = out.groupby(["customer_id", "step"])["transaction_id"].transform("count") - 1
    out["amount_1h"] = out.groupby(["customer_id", "step"])["amount"].transform("sum") - out.amount
    out["new_device"] = (~out.duplicated(["customer_id", "device_id"])).astype(int)
    out["new_location"] = (~out.duplicated(["customer_id", "location"])).astype(int)
    out["balance_delta_ratio"] = (out.balance_before - out.balance_after).abs() / out.balance_before.clip(lower=1)
    type_map = {"CASH_IN": 0, "CASH_OUT": 1, "DEBIT": 2, "PAYMENT": 3, "TRANSFER": 4}
    out["transaction_type_code"] = out.transaction_type.map(type_map).fillna(4)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/transactions.csv"))
    parser.add_argument("--model-out", type=Path, default=Path("models/xgb_fraud.joblib"))
    parser.add_argument("--experiment", default="sentinel-fraud")
    parser.add_argument("--n-estimators", type=int, default=250)
    args = parser.parse_args()
    df = engineer(pd.read_csv(args.data))
    columns = feature_columns()
    X, y = df[columns].replace([np.inf, -np.inf], 0).fillna(0), df.is_fraud
    x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=.2, random_state=42, stratify=y)
    scale_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    mlflow.set_experiment(args.experiment)
    with mlflow.start_run():
        model = XGBClassifier(
            n_estimators=args.n_estimators, max_depth=5, learning_rate=.06, subsample=.8, colsample_bytree=.8,
            scale_pos_weight=scale_weight, eval_metric="aucpr", random_state=42,
        )
        model.fit(x_train, y_train)
        probability = model.predict_proba(x_test)[:, 1]
        pr_auc = average_precision_score(y_test, probability)
        precision, recall, thresholds = precision_recall_curve(y_test, probability)
        f1 = 2 * precision * recall / np.clip(precision + recall, 1e-9, None)
        threshold = float(thresholds[np.argmax(f1[:-1])])
        mlflow.log_params({"model": "XGBoost", "scale_pos_weight": scale_weight, "features": len(columns), "n_estimators": args.n_estimators})
        mlflow.log_metrics({"pr_auc": pr_auc, "best_f1_threshold": threshold, "fraud_rate": float(y.mean())})
        args.model_out.parent.mkdir(exist_ok=True)
        joblib.dump(
            {"model": model, "review_threshold": threshold, "feature_columns": columns},
            args.model_out,
        )
        mlflow.log_artifact(str(args.model_out))
    print(f"PR AUC: {pr_auc:.4f}; recommended threshold: {threshold:.3f}")
    print(classification_report(y_test, probability >= threshold, digits=3))


if __name__ == "__main__":
    main()
