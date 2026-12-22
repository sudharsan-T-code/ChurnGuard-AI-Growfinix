import joblib
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

DATA_PATH = Path("data/raw/ecommerce_customer_churn_large.csv")
MODEL_PATH = Path("models/best_churn_pipeline.joblib")

RESULT_DIR = Path("results")
FIGURE_DIR = RESULT_DIR / "figures"

FEATURES = [
    "age",
    "tenure_months",
    "avg_order_value",
    "total_orders",
    "last_purchase_days_ago",
    "support_tickets",
    "gender",
    "city",
    "subscription_type"
]

print("\n========== LOADING MODEL ==========")

model = joblib.load(MODEL_PATH)
df = pd.read_csv(DATA_PATH)

X = df[FEATURES]
y = df["churn"]

# Recreate the original held-out test split.
_, X_test, _, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Test records:", len(X_test))

print("\n========== PERMUTATION IMPORTANCE ==========")

importance = permutation_importance(
    model,
    X_test,
    y_test,
    scoring="average_precision",
    n_repeats=5,
    random_state=42,
    n_jobs=1
)

importance_df = pd.DataFrame({
    "Feature": FEATURES,
    "Importance_Mean": importance.importances_mean,
    "Importance_Std": importance.importances_std
})

importance_df = importance_df.sort_values(
    "Importance_Mean",
    ascending=False
)

importance_df.to_csv(
    RESULT_DIR / "feature_importance.csv",
    index=False
)

print("\n========== FEATURE IMPORTANCE RANKING ==========")
print(importance_df.round(6).to_string(index=False))

# Visualization
fig, ax = plt.subplots(figsize=(10, 6))

ax.barh(
    importance_df["Feature"],
    importance_df["Importance_Mean"],
    xerr=importance_df["Importance_Std"]
)

ax.set_title("Customer Churn - Permutation Feature Importance")
ax.set_xlabel("Decrease in Average Precision")
ax.set_ylabel("Feature")
ax.invert_yaxis()

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "feature_importance.png",
    dpi=160
)

plt.close()

print("\nGenerated:")
print("results/feature_importance.csv")
print("results/figures/feature_importance.png")

print("\nFeature importance analysis completed!")
