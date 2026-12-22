import json
from pathlib import Path

import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix
)

RESULTS = Path("results")

predictions = pd.read_csv(
    RESULTS / "test_predictions.csv"
)

with open(RESULTS / "validation_threshold.json") as file:
    threshold_data = json.load(file)

y_true = predictions["actual_churn"]
probabilities = predictions["churn_probability"]

optimized_threshold = threshold_data["optimized_threshold"]

thresholds = {
    "Default (0.50)": 0.50,
    "Validation Optimized": optimized_threshold
}

results = []

for name, threshold in thresholds.items():

    y_pred = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    specificity = tn / (tn + fp)

    results.append({
        "Threshold Strategy": name,
        "Threshold": threshold,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "Recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "F1 Score": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "Specificity": specificity,
        "Balanced Accuracy": balanced_accuracy_score(
            y_true, y_pred
        ),
        "True Negatives": tn,
        "False Positives": fp,
        "False Negatives": fn,
        "True Positives": tp
    })

comparison = pd.DataFrame(results)

comparison.to_csv(
    RESULTS / "threshold_comparison.csv",
    index=False
)

print("\n========== THRESHOLD DIAGNOSTICS ==========")
print(comparison.round(4).to_string(index=False))

print("\nSaved: results/threshold_comparison.csv")
