import pandas as pd

DATA_PATH = "data/raw/ecommerce_customer_churn_large.csv"

df = pd.read_csv(DATA_PATH)

print("\n========== DATASET SUMMARY ==========")
print("Shape:", df.shape)
print("Unique customer IDs:", df["customer_id"].nunique())
print("Duplicate customer IDs:", df["customer_id"].duplicated().sum())

print("\n========== NUMERICAL STATISTICS ==========")
numeric_cols = [
    "age",
    "tenure_months",
    "avg_order_value",
    "total_orders",
    "last_purchase_days_ago",
    "support_tickets"
]

print(df[numeric_cols].describe().round(2))

print("\n========== CATEGORICAL VALUES ==========")
categorical_cols = [
    "gender",
    "city",
    "subscription_type"
]

for col in categorical_cols:
    print(f"\n{col}:")
    print(df[col].value_counts(dropna=False))

print("\n========== CHURN RATE BY CATEGORIES ==========")
for col in categorical_cols:
    print(f"\n{col}:")
    result = df.groupby(col, dropna=False)["churn"].agg(
        Customers="count",
        Churn_Rate="mean"
    )
    result["Churn_Rate"] *= 100
    print(result.round(2))

print("\n========== CHURN CORRELATION ==========")
correlations = (
    df[numeric_cols]
    .corrwith(df["churn"])
    .sort_values(ascending=False)
)
print(correlations.round(4))

print("\n========== INVALID VALUE CHECK ==========")
checks = {
    "age": df["age"].between(0, 110),
    "tenure_months": df["tenure_months"] >= 0,
    "avg_order_value": df["avg_order_value"] >= 0,
    "total_orders": df["total_orders"] >= 0,
    "last_purchase_days_ago": df["last_purchase_days_ago"] >= 0,
    "support_tickets": df["support_tickets"] >= 0,
}

for col, valid in checks.items():
    print(f"{col}: {len(df) - valid.sum()} invalid rows")

print("\n========== TARGET VALIDATION ==========")
print("Unique target values:", sorted(df["churn"].unique()))
print("Target distribution:")
print(df["churn"].value_counts())

print("\nAdvanced validation completed.")
