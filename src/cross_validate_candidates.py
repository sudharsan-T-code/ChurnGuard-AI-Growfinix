from pathlib import Path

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
    roc_auc_score
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path("data/raw/ecommerce_customer_churn_large.csv")
RESULT_DIR = Path("results")

RANDOM_STATE = 42
FOLDS = 5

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

EXPERIMENTS = [
    ("All Features - Balanced", ALL_FEATURES, "balanced"),
    ("All Features - Unweighted", ALL_FEATURES, None),
    ("3 Features - Balanced", BEHAVIOURAL_FEATURES, "balanced"),
    ("3 Features - Unweighted", BEHAVIOURAL_FEATURES, None)
]


def build_pipeline(features, class_weight):

    numeric = [
        col for col in features
        if col in NUMERIC_FEATURES
    ]

    categorical = [
        col for col in features
        if col in CATEGORICAL_FEATURES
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

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            class_weight=class_weight,
            max_iter=1000,
            random_state=RANDOM_STATE
        ))
    ])


print("\n========== LOADING DATASET ==========")

df = pd.read_csv(DATA_PATH)

X = df[ALL_FEATURES]
y = df["churn"].astype(int)

print("Records:", len(df))
print("Features:", len(ALL_FEATURES))
print("Cross-validation folds:", FOLDS)

cv = StratifiedKFold(
    n_splits=FOLDS,
    shuffle=True,
    random_state=RANDOM_STATE
)

fold_results = []

for name, features, class_weight in EXPERIMENTS:

    print(f"\n========== {name} ==========")

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X, y), start=1
    ):

        X_train = X.iloc[train_idx][features]
        X_val = X.iloc[val_idx][features]

        y_train = y.iloc[train_idx]
        y_val = y.iloc[val_idx]

        model = build_pipeline(features, class_weight)

        model.fit(X_train, y_train)

        probabilities = model.predict_proba(X_val)[:, 1]
        predictions = (probabilities >= 0.5).astype(int)

        metrics = {
            "experiment": name,
            "fold": fold,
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
            "balanced_accuracy": balanced_accuracy_score(
                y_val, predictions
            ),
            "roc_auc": roc_auc_score(
                y_val, probabilities
            ),
            "average_precision": average_precision_score(
                y_val, probabilities
            )
        }

        fold_results.append(metrics)

        print(
            f"Fold {fold}: "
            f"PR-AUC={metrics['average_precision']:.4f} | "
            f"ROC-AUC={metrics['roc_auc']:.4f} | "
            f"F1={metrics['f1_score']:.4f}"
        )


# Save individual fold results
fold_df = pd.DataFrame(fold_results)

fold_df.to_csv(
    RESULT_DIR / "cross_validation_fold_results.csv",
    index=False
)


# Generate mean and standard deviation
metric_columns = [
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "balanced_accuracy",
    "roc_auc",
    "average_precision"
]

summary_rows = []

for name, group in fold_df.groupby("experiment"):

    row = {"experiment": name}

    for metric in metric_columns:
        row[f"{metric}_mean"] = group[metric].mean()
        row[f"{metric}_std"] = group[metric].std()

    summary_rows.append(row)

summary = pd.DataFrame(summary_rows)

summary = summary.sort_values(
    "average_precision_mean",
    ascending=False
)

summary.to_csv(
    RESULT_DIR / "cross_validation_summary.csv",
    index=False
)

print("\n========== FIVE-FOLD CROSS-VALIDATION SUMMARY ==========")

display_columns = [
    "experiment",
    "f1_score_mean",
    "f1_score_std",
    "roc_auc_mean",
    "roc_auc_std",
    "average_precision_mean",
    "average_precision_std"
]

print(
    summary[display_columns]
    .round(5)
    .to_string(index=False)
)

print("\nGenerated:")
print("results/cross_validation_fold_results.csv")
print("results/cross_validation_summary.csv")

print("\nFive-fold cross-validation completed!")
