# Real dataset run

## Data source

The real dataset run uses [PaySim: Synthetic Financial Datasets For Fraud Detection](https://www.kaggle.com/datasets/ealaxi/paysim1), downloaded through the Kaggle API on 24 November 2026. The source license shown by Kaggle is CC BY SA 4.0.

For repeatability on a laptop, the run uses the first 500,000 time ordered source rows. This slice contains 233 fraud transactions, a 0.047 percent fraud rate, or about one fraud for every 2,145 non fraud transactions. The downloaded source file is intentionally ignored by Git.

## Validation result

| Metric | Observed value |
| --- | ---: |
| Evaluation rows | 100,000 |
| Fraud positives | 47 |
| PR AUC | 0.2146 |
| Selected F1 threshold | 0.993 |
| Precision at selected threshold | 1.000 |
| Recall at selected threshold | 0.170 |

The model is an XGBoost classifier with `scale_pos_weight` computed from the training fold and 150 trees. The run and the serialized model are stored locally in MLflow and `models/xgb_fraud.joblib` respectively.

## Interpretation and limitations

The PR AUC is materially above the 0.00047 random baseline, but 47 positive validation cases are too few to claim a production ready model. The threshold favors very high precision and only recalls 17 percent of observed fraud. For the submission, present this as a baseline and discuss threshold tuning against analyst review capacity. The next experiment should use a larger time based split, stronger identities or device attributes, calibration, and precision at a fixed alert budget.
