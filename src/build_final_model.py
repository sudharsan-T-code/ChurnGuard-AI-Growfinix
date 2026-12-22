import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# =====================================================
# CONFIGURATION
# =====================================================

RANDOM_STATE = 42
FOLDS = 5

DATA_PATH = Path("data/raw/ecommerce_customer_churn_large.csv")

MODEL_DIR = Path("models")
RESULT_DIR = Path("results")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "tenure_months",
    "last_purchase_days_ago",
    "support_tickets"
]

TARGET = "churn"


# =====================================================
# LOAD DATA
# =====================================================

print("\n========== LOADING DATASET ==========")

df = pd.read_csv(DATA_PATH)

X = df[FEATURES].copy()
y = df[TARGET].astype(int)

print("Dataset records:", len(df))
print("Selected features:", FEATURES)

print("\nTarget distribution:")
print(y.value_counts())


# =====================================================
# BUILD FINAL PIPELINE
# =====================================================

def build_model():

    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=RANDOM_STATE
        ))
    ])


# =====================================================
# FIVE-FOLD OUT-OF-FOLD PREDICTIONS
# =====================================================

print("\n========== GENERATING OUT-OF-FOLD PREDICTIONS ==========")

cv = StratifiedKFold(
    n_splits=FOLDS,
    shuffle=True,
    random_state=RANDOM_STATE
)

oof_probabilities = cross_val_predict(
    build_model(),
    X,
    y,
    cv=cv,
    method="predict_proba",
    n_jobs=1
)[:, 1]

print("Out-of-fold predictions generated:", len(oof_probabilities))


# =====================================================
# EVALUATION AT DEFAULT THRESHOLD
# =====================================================

default_threshold = 0.50

default_predictions = (
    oof_probabilities >= default_threshold
).astype(int)

default_metrics = {
    "accuracy": float(accuracy_score(y, default_predictions)),
    "precision": float(precision_score(
        y, default_predictions, zero_division=0
    )),
    "recall": float(recall_score(
        y, default_predictions, zero_division=0
    )),
    "f1_score": float(f1_score(
        y, default_predictions, zero_division=0
    )),
    "balanced_accuracy": float(
        balanced_accuracy_score(y, default_predictions)
    ),
    "roc_auc": float(roc_auc_score(y, oof_probabilities)),
    "average_precision": float(
        average_precision_score(y, oof_probabilities)
    )
}

print("\n========== OOF METRICS AT THRESHOLD 0.50 ==========")

for name, value in default_metrics.items():
    print(f"{name}: {value:.5f}")


# =====================================================
# THRESHOLD OPTIMIZATION
# =====================================================

print("\n========== THRESHOLD OPTIMIZATION ==========")

precision, recall, thresholds = precision_recall_curve(
    y,
    oof_probabilities
)

f1_values = (
    2 * precision[:-1] * recall[:-1]
    / (precision[:-1] + recall[:-1] + 1e-12)
)

best_index = int(np.argmax(f1_values))

best_threshold = float(thresholds[best_index])

optimized_predictions = (
    oof_probabilities >= best_threshold
).astype(int)

optimized_f1 = float(
    f1_score(y, optimized_predictions, zero_division=0)
)

print("Selected threshold:", round(best_threshold, 5))
print("OOF F1 at selected threshold:", round(optimized_f1, 5))

print(
    "\nNote: Optimized OOF F1 is a threshold-selection result, "
    "not an independent performance estimate."
)


# =====================================================
# SAVE CROSS-VALIDATION RESULTS
# =====================================================

oof_predictions = pd.DataFrame({
    "actual_churn": y.to_numpy(),
    "churn_probability": oof_probabilities,
    "predicted_at_050": default_predictions,
    "predicted_at_optimized_threshold": optimized_predictions
})

oof_predictions.to_csv(
    RESULT_DIR / "final_oof_predictions.csv",
    index=False
)

cv_report = {
    "model": "Logistic Regression",
    "features": FEATURES,
    "class_weight": "balanced",
    "cross_validation": "StratifiedKFold",
    "folds": FOLDS,
    "random_state": RANDOM_STATE,
    "default_threshold_metrics": default_metrics,
    "optimized_threshold": best_threshold,
    "optimized_oof_f1": optimized_f1
}

with open(
    RESULT_DIR / "final_cross_validation_metrics.json",
    "w"
) as file:
    json.dump(cv_report, file, indent=4)


# =====================================================
# TRAIN FINAL MODEL ON ALL RECORDS
# =====================================================

print("\n========== TRAINING FINAL MODEL ==========")

final_model = build_model()

final_model.fit(X, y)

MODEL_PATH = MODEL_DIR / "final_churn_pipeline.joblib"

joblib.dump(
    final_model,
    MODEL_PATH,
    compress=3
)

print("Final model saved:", MODEL_PATH)


# =====================================================
# EXPORT MODEL COEFFICIENTS
# =====================================================

classifier = final_model.named_steps["classifier"]

coefficients = pd.DataFrame({
    "Feature": FEATURES,
    "Standardized_Coefficient": classifier.coef_[0]
})

coefficients["Absolute_Coefficient"] = (
    coefficients["Standardized_Coefficient"].abs()
)

coefficients = coefficients.sort_values(
    "Absolute_Coefficient",
    ascending=False
)

coefficients.to_csv(
    RESULT_DIR / "final_model_coefficients.csv",
    index=False
)

print("\n========== MODEL COEFFICIENTS ==========")
print(coefficients.round(5).to_string(index=False))


# =====================================================
# MODEL METADATA
# =====================================================

metadata = {
    "project": "Customer Churn Prediction",
    "algorithm": "Logistic Regression",
    "features": FEATURES,
    "target": TARGET,
    "class_weight": "balanced",
    "threshold": best_threshold,
    "cross_validation_folds": FOLDS,
    "training_records": len(df),
    "random_state": RANDOM_STATE,
    "model_file": "final_churn_pipeline.joblib"
}

with open(
    MODEL_DIR / "final_model_metadata.json",
    "w"
) as file:
    json.dump(metadata, file, indent=4)


# =====================================================
# COMPLETION
# =====================================================

print("\n========== FINAL ARTIFACTS ==========")

for path in [
    MODEL_PATH,
    MODEL_DIR / "final_model_metadata.json",
    RESULT_DIR / "final_cross_validation_metrics.json",
    RESULT_DIR / "final_model_coefficients.csv",
    RESULT_DIR / "final_oof_predictions.csv"
]:
    print(f"{path}: {path.stat().st_size:,} bytes")

print("\nFinal Customer Churn model created successfully!")
