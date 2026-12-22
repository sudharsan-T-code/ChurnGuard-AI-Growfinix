from pathlib import Path

import json
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    precision_recall_curve
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path("data/raw/ecommerce_customer_churn_large.csv")
RESULT_PATH = Path("results/feature_ablation_validation.csv")

RANDOM_STATE = 42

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

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

BEHAVIOURAL_FEATURES = [
    "tenure_months",
    "last_purchase_days_ago",
    "support_tickets"
]

# =====================================================
# LOAD AND SPLIT DATA
# =====================================================

print("\n========== LOADING DATA ==========")

df = pd.read_csv(DATA_PATH)

X = df[ALL_FEATURES]
y = df["churn"].astype(int)

X_train_val, _, y_train_val, _ = train_test_split(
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


# =====================================================
# EXPERIMENT CONFIGURATIONS
# =====================================================

experiments = [
    ("All features - Balanced", ALL_FEATURES, "balanced"),
    ("All features - Unweighted", ALL_FEATURES, None),
    ("Behavioural features - Balanced", BEHAVIOURAL_FEATURES, "balanced"),
    ("Behavioural features - Unweighted", BEHAVIOURAL_FEATURES, None)
]

results = []


# =====================================================
# RUN EXPERIMENTS
# =====================================================

for name, features, class_weight in experiments:

    print(f"\n========== {name} ==========")

    numeric = [
        feature for feature in features
        if feature in NUMERIC_FEATURES
    ]

    categorical = [
        feature for feature in features
        if feature in CATEGORICAL_FEATURES
    ]

    transformers = []

    if numeric:
        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])

        transformers.append(
            ("numeric", numeric_pipeline, numeric)
        )

    if categorical:
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ])

        transformers.append(
            ("categorical", categorical_pipeline, categorical)
        )

    preprocessor = ColumnTransformer(
        transformers=transformers
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            C=1.0,
            class_weight=class_weight,
            max_iter=1000,
            random_state=RANDOM_STATE
        ))
    ])

    pipeline.fit(
        X_train[features],
        y_train
    )

    probabilities = pipeline.predict_proba(
        X_val[features]
    )[:, 1]

    predictions = (probabilities >= 0.5).astype(int)

    precision, recall, thresholds = precision_recall_curve(
        y_val,
        probabilities
    )

    f1_values = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-12)
    )

    best_index = int(np.argmax(f1_values))
    best_threshold = float(thresholds[best_index])

    optimized_predictions = (
        probabilities >= best_threshold
    ).astype(int)

    metrics = {
        "experiment": name,
        "feature_count": len(features),
        "class_weight": str(class_weight),
        "accuracy_at_050": accuracy_score(y_val, predictions),
        "precision_at_050": precision_score(
            y_val, predictions, zero_division=0
        ),
        "recall_at_050": recall_score(
            y_val, predictions, zero_division=0
        ),
        "f1_at_050": f1_score(
            y_val, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(y_val, probabilities),
        "average_precision": average_precision_score(
            y_val, probabilities
        ),
        "optimized_threshold": best_threshold,
        "optimized_f1": f1_score(
            y_val, optimized_predictions, zero_division=0
        ),
        "balanced_accuracy_at_050": balanced_accuracy_score(
            y_val, predictions
        )
    }

    results.append(metrics)

    print("PR-AUC:", round(metrics["average_precision"], 4))
    print("ROC-AUC:", round(metrics["roc_auc"], 4))
    print("F1 at 0.50:", round(metrics["f1_at_050"], 4))
    print("Optimized threshold:", round(best_threshold, 4))
    print("Optimized F1:", round(metrics["optimized_f1"], 4))


# =====================================================
# SAVE COMPARISON
# =====================================================

comparison = pd.DataFrame(results)

comparison = comparison.sort_values(
    "average_precision",
    ascending=False
)

comparison.to_csv(RESULT_PATH, index=False)

print("\n========== FEATURE ABLATION COMPARISON ==========")
print(comparison.round(4).to_string(index=False))

print("\nSaved:", RESULT_PATH)
print("\nFeature ablation experiments completed!")
