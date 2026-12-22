import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score,
    accuracy_score
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

DATA_PATH = Path("data/raw/ecommerce_customer_churn_large.csv")
RESULT_DIR = Path("results")
MODEL_DIR = Path("models")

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
TARGET = "churn"

RANDOM_STATE = 42

print("\n========== LOADING DATA ==========")

df = pd.read_csv(DATA_PATH)

X = df[FEATURES]
y = df[TARGET].astype(int)

# Reproduce the original train/validation split.
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y,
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

# X_test and y_test are deliberately not used below.

print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Features:", len(FEATURES))


# =====================================================
# PREPROCESSING
# =====================================================

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    ))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)
    ],
    remainder="drop",
    sparse_threshold=0.0
)


# =====================================================
# MODELS
# =====================================================

models = {
    "HistGradientBoosting": HistGradientBoostingClassifier(
        max_iter=180,
        learning_rate=0.05,
        max_leaf_nodes=20,
        min_samples_leaf=50,
        l2_regularization=5.0,
        random_state=RANDOM_STATE
    ),

    "Extra Trees": ExtraTreesClassifier(
        n_estimators=180,
        max_depth=18,
        min_samples_leaf=10,
        max_features="sqrt",
        class_weight="balanced",
        n_jobs=2,
        random_state=RANDOM_STATE
    )
}


# =====================================================
# TRAINING AND VALIDATION
# =====================================================

new_results = []

for name, classifier in models.items():

    print(f"\n========== TRAINING {name} ==========")

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    start = time.time()

    pipeline.fit(X_train, y_train)

    elapsed = time.time() - start

    probabilities = pipeline.predict_proba(X_val)[:, 1]

    predictions = (probabilities >= 0.5).astype(int)

    metrics = {
        "model": name,
        "accuracy": accuracy_score(y_val, predictions),
        "precision": precision_score(
            y_val, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_val, predictions, zero_division=0
        ),
        "f1_score": f1_score(
            y_val, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(y_val, probabilities),
        "average_precision": average_precision_score(
            y_val, probabilities
        ),
        "training_seconds": round(elapsed, 2)
    }

    new_results.append(metrics)

    print("Training time:", round(elapsed, 2), "seconds")
    print("Validation ROC-AUC:", round(metrics["roc_auc"], 4))
    print("Validation PR-AUC:", round(metrics["average_precision"], 4))
    print("Validation F1:", round(metrics["f1_score"], 4))

    model_filename = (
        "experimental_hist_gradient_boosting.joblib"
        if name == "HistGradientBoosting"
        else "experimental_extra_trees.joblib"
    )

    joblib.dump(
        pipeline,
        MODEL_DIR / model_filename,
        compress=3
    )


# =====================================================
# COMPARE AGAINST ORIGINAL MODELS
# =====================================================

original_results = pd.read_csv(
    RESULT_DIR / "model_comparison_validation.csv"
)

original_results = original_results[
    [
        "model",
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
        "average_precision"
    ]
]

new_df = pd.DataFrame(new_results)

comparison = pd.concat(
    [original_results, new_df],
    ignore_index=True
)

comparison = comparison.sort_values(
    "average_precision",
    ascending=False
)

comparison.to_csv(
    RESULT_DIR / "advanced_model_comparison_validation.csv",
    index=False
)

print("\n========== COMPLETE VALIDATION COMPARISON ==========")
print(comparison.round(4).to_string(index=False))

print("\nSaved: results/advanced_model_comparison_validation.csv")

print("\nAdvanced model experiments completed!")
