import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import json
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from xgboost import XGBClassifier


# =========================================================
# 1. CONFIGURATION
# =========================================================

RANDOM_STATE = 42

DATA_PATH = Path("data/raw/ecommerce_customer_churn_large.csv")
MODEL_DIR = Path("models")
RESULT_DIR = Path("results")
FIGURE_DIR = RESULT_DIR / "figures"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "churn"

NUMERIC_FEATURES = [
    "age",
    "tenure_months",
    "avg_order_value",
    "total_orders",
    "last_purchase_days_ago",
    "support_tickets"
]

CATEGORICAL_FEATURES = [
    "gender",
    "city",
    "subscription_type"
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


# =========================================================
# 2. LOAD DATA
# =========================================================

print("\n========== LOADING DATASET ==========")

df = pd.read_csv(DATA_PATH)

X = df[FEATURES].copy()
y = df[TARGET].astype(int)

print("Dataset shape:", df.shape)
print("Feature count:", len(FEATURES))
print("Target distribution:")
print(y.value_counts())


# =========================================================
# 3. TRAIN / VALIDATION / TEST SPLIT
# =========================================================

print("\n========== DATA SPLITTING ==========")

X_train_val, X_test, y_train_val, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val,
    y_train_val,
    test_size=0.25,
    random_state=RANDOM_STATE,
    stratify=y_train_val
)

print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))


# =========================================================
# 4. PREPROCESSING PIPELINE
# =========================================================

def build_preprocessor():

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=True
        ))
    ])

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)
        ],
        remainder="drop",
        sparse_threshold=0.3
    )


def build_pipeline(model):

    return Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", model)
    ])


# =========================================================
# 5. MODEL DEFINITIONS
# =========================================================

negative_count = int((y_train == 0).sum())
positive_count = int((y_train == 1).sum())

scale_pos_weight = negative_count / positive_count

models = {

    "Logistic Regression": build_pipeline(
        LogisticRegression(
            C=1.0,
            class_weight="balanced",
            max_iter=1000,
            random_state=RANDOM_STATE
        )
    ),

    "Random Forest": build_pipeline(
        RandomForestClassifier(
            n_estimators=180,
            max_depth=16,
            min_samples_leaf=5,
            max_features="sqrt",
            class_weight="balanced_subsample",
            n_jobs=2,
            random_state=RANDOM_STATE
        )
    ),

    "XGBoost": build_pipeline(
        XGBClassifier(
            n_estimators=220,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            min_child_weight=5,
            reg_lambda=2.0,
            scale_pos_weight=scale_pos_weight,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=2,
            random_state=RANDOM_STATE
        )
    )
}


# =========================================================
# 6. EVALUATION FUNCTION
# =========================================================

def evaluate_model(y_true, probabilities, threshold=0.5):

    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    specificity = tn / (tn + fp) if (tn + fp) else 0.0

    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(
            y_true, predictions, zero_division=0
        )),
        "recall": float(recall_score(
            y_true, predictions, zero_division=0
        )),
        "f1_score": float(f1_score(
            y_true, predictions, zero_division=0
        )),
        "specificity": float(specificity),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, predictions)
        ),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "average_precision": float(
            average_precision_score(y_true, probabilities)
        ),
        "threshold": float(threshold),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp)
    }


# =========================================================
# 7. TRAIN AND COMPARE MODELS
# =========================================================

print("\n========== MODEL TRAINING ==========")

fitted_models = {}
validation_probabilities = {}
comparison_results = []

# Majority/prior baseline
baseline = DummyClassifier(strategy="prior")
baseline.fit(X_train, y_train)

baseline_probabilities = baseline.predict_proba(X_val)[:, 1]

comparison_results.append({
    "model": "Dummy Baseline",
    **evaluate_model(y_val, baseline_probabilities)
})

for name, pipeline in models.items():

    print(f"\nTraining {name}...")

    start_time = time.time()

    pipeline.fit(X_train, y_train)

    elapsed = time.time() - start_time

    val_probabilities = pipeline.predict_proba(X_val)[:, 1]

    fitted_models[name] = pipeline
    validation_probabilities[name] = val_probabilities

    metrics = evaluate_model(
        y_val,
        val_probabilities
    )

    comparison_results.append({
        "model": name,
        **metrics,
        "training_seconds": round(elapsed, 2)
    })

    print("Training time:", round(elapsed, 2), "seconds")
    print("Validation F1:", round(metrics["f1_score"], 4))
    print("Validation ROC-AUC:", round(metrics["roc_auc"], 4))
    print("Validation PR-AUC:", round(metrics["average_precision"], 4))


# =========================================================
# 8. SAVE VALIDATION COMPARISON
# =========================================================

comparison_df = pd.DataFrame(comparison_results)

comparison_df = comparison_df.sort_values(
    by="average_precision",
    ascending=False
)

comparison_df.to_csv(
    RESULT_DIR / "model_comparison_validation.csv",
    index=False
)

print("\n========== VALIDATION MODEL COMPARISON ==========")
print(comparison_df.round(4).to_string(index=False))


# =========================================================
# 9. SELECT BEST MODEL
# =========================================================

best_model_name = max(
    models.keys(),
    key=lambda name: (
        comparison_df.loc[
            comparison_df["model"] == name,
            "average_precision"
        ].iloc[0],
        comparison_df.loc[
            comparison_df["model"] == name,
            "roc_auc"
        ].iloc[0]
    )
)

print("\nSelected model:", best_model_name)

best_validation_probabilities = validation_probabilities[
    best_model_name
]


# =========================================================
# 10. VALIDATION THRESHOLD OPTIMIZATION
# =========================================================

precision_values, recall_values, thresholds = (
    precision_recall_curve(
        y_val,
        best_validation_probabilities
    )
)

f1_values = (
    2 * precision_values[:-1] * recall_values[:-1]
    / (
        precision_values[:-1]
        + recall_values[:-1]
        + 1e-12
    )
)

best_threshold_index = int(np.argmax(f1_values))

best_threshold = float(thresholds[best_threshold_index])

print("\n========== THRESHOLD OPTIMIZATION ==========")
print("Default threshold: 0.50")
print("Optimized threshold:", round(best_threshold, 4))
print("Validation F1 at optimized threshold:",
      round(float(f1_values[best_threshold_index]), 4))


with open(RESULT_DIR / "validation_threshold.json", "w") as file:
    json.dump({
        "selected_model": best_model_name,
        "optimization_metric": "F1-score",
        "optimized_threshold": best_threshold
    }, file, indent=4)


# =========================================================
# 11. REFIT BEST MODEL ON TRAIN + VALIDATION DATA
# =========================================================

print("\n========== FINAL MODEL TRAINING ==========")

final_model = clone(models[best_model_name])

start_time = time.time()

final_model.fit(X_train_val, y_train_val)

final_training_time = time.time() - start_time

print("Final training time:",
      round(final_training_time, 2), "seconds")


# =========================================================
# 12. FINAL TEST EVALUATION
# =========================================================

print("\n========== FINAL TEST EVALUATION ==========")

test_probabilities = final_model.predict_proba(X_test)[:, 1]

test_metrics = evaluate_model(
    y_test,
    test_probabilities,
    threshold=best_threshold
)

test_metrics["selected_model"] = best_model_name
test_metrics["training_records"] = len(X_train_val)
test_metrics["validation_records"] = len(X_val)
test_metrics["testing_records"] = len(X_test)
test_metrics["final_training_seconds"] = round(
    final_training_time, 2
)

print(json.dumps(test_metrics, indent=4))


# =========================================================
# 13. SAVE FINAL MODEL AND RESULTS
# =========================================================

joblib.dump(
    final_model,
    MODEL_DIR / "best_churn_pipeline.joblib",
    compress=3
)

with open(RESULT_DIR / "final_test_metrics.json", "w") as file:
    json.dump(test_metrics, file, indent=4)

pd.DataFrame([test_metrics]).to_csv(
    RESULT_DIR / "final_test_metrics.csv",
    index=False
)

test_predictions = pd.DataFrame({
    "actual_churn": y_test.to_numpy(),
    "churn_probability": test_probabilities,
    "predicted_churn": (
        test_probabilities >= best_threshold
    ).astype(int)
})

test_predictions.to_csv(
    RESULT_DIR / "test_predictions.csv",
    index=False
)

metadata = {
    "selected_model": best_model_name,
    "target": TARGET,
    "features": FEATURES,
    "excluded_columns": ["customer_id"],
    "optimized_threshold": best_threshold,
    "random_state": RANDOM_STATE,
    "dataset_records": len(df),
    "training_records": len(X_train_val),
    "validation_records": len(X_val),
    "testing_records": len(X_test)
}

with open(MODEL_DIR / "model_metadata.json", "w") as file:
    json.dump(metadata, file, indent=4)


# =========================================================
# 14. CONFUSION MATRIX VISUALIZATION
# =========================================================

test_predictions_array = (
    test_probabilities >= best_threshold
).astype(int)

cm = confusion_matrix(
    y_test,
    test_predictions_array,
    labels=[0, 1]
)

fig, ax = plt.subplots(figsize=(7, 6))

image = ax.imshow(cm, interpolation="nearest")

ax.set_title(f"Confusion Matrix - {best_model_name}")
ax.set_xlabel("Predicted Label")
ax.set_ylabel("Actual Label")

ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(["Not Churned", "Churned"])
ax.set_yticklabels(["Not Churned", "Churned"])

for i in range(2):
    for j in range(2):
        ax.text(
            j,
            i,
            f"{cm[i, j]:,}",
            ha="center",
            va="center",
            fontsize=13
        )

fig.colorbar(image, ax=ax)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "confusion_matrix_best_model.png",
    dpi=160
)

plt.close()


# =========================================================
# 15. COMPLETION
# =========================================================

print("\n========== GENERATED ARTIFACTS ==========")

for path in [
    MODEL_DIR / "best_churn_pipeline.joblib",
    MODEL_DIR / "model_metadata.json",
    RESULT_DIR / "model_comparison_validation.csv",
    RESULT_DIR / "validation_threshold.json",
    RESULT_DIR / "final_test_metrics.json",
    RESULT_DIR / "final_test_metrics.csv",
    RESULT_DIR / "test_predictions.csv",
    FIGURE_DIR / "confusion_matrix_best_model.png"
]:
    print(path)

print("\nMachine learning training completed successfully!")
