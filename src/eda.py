from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATA_PATH = Path("data/raw/ecommerce_customer_churn_large.csv")
OUTPUT_DIR = Path("results/eda")
FIGURE_DIR = Path("results/figures")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)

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

print("\n========== CUSTOMER CHURN EDA ==========")
print("Dataset shape:", df.shape)

# 1. Target distribution
target_counts = df[TARGET].value_counts().sort_index()
target_summary = pd.DataFrame({
    "Customers": target_counts,
    "Percentage": target_counts / len(df) * 100
})

target_summary.to_csv(OUTPUT_DIR / "churn_distribution.csv")

print("\n========== CHURN DISTRIBUTION ==========")
print(target_summary.round(2))

fig, ax = plt.subplots(figsize=(7, 5))
bars = ax.bar(
    ["Not Churned", "Churned"],
    target_counts.values
)

ax.set_title("Customer Churn Distribution")
ax.set_ylabel("Number of Customers")

for bar, value in zip(bars, target_counts.values):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{value:,}",
        ha="center",
        va="bottom"
    )

plt.tight_layout()
plt.savefig(FIGURE_DIR / "churn_distribution.png", dpi=160)
plt.close()

# 2. Numerical feature statistics by churn
numeric_summary = df.groupby(TARGET)[NUMERIC_FEATURES].agg(
    ["mean", "median", "std"]
)

numeric_summary.to_csv(OUTPUT_DIR / "numeric_summary_by_churn.csv")

print("\n========== NUMERICAL SUMMARY BY CHURN ==========")
print(numeric_summary.round(2))

# 3. Numerical feature distributions
fig, axes = plt.subplots(2, 3, figsize=(16, 9))

for feature, ax in zip(NUMERIC_FEATURES, axes.flatten()):
    for churn_value, label in [(0, "Not Churned"), (1, "Churned")]:
        values = df.loc[df[TARGET] == churn_value, feature]

        ax.hist(
            values,
            bins=30,
            alpha=0.55,
            density=True,
            label=label
        )

    ax.set_title(feature.replace("_", " ").title())
    ax.set_xlabel(feature)
    ax.set_ylabel("Density")
    ax.legend()

fig.suptitle("Numerical Feature Distributions by Churn", fontsize=15)
plt.tight_layout()
plt.savefig(FIGURE_DIR / "numeric_distributions.png", dpi=160)
plt.close()

# 4. Categorical feature churn rates
categorical_rows = []

fig, axes = plt.subplots(1, 3, figsize=(17, 5))

for feature, ax in zip(CATEGORICAL_FEATURES, axes):
    rates = df.groupby(feature, observed=True)[TARGET].agg(
        ["count", "mean"]
    )

    rates["churn_rate_percent"] = rates["mean"] * 100

    for category, row in rates.iterrows():
        categorical_rows.append({
            "Feature": feature,
            "Category": category,
            "Customers": row["count"],
            "Churn_Rate_Percent": row["churn_rate_percent"]
        })

    ax.bar(
        rates.index.astype(str),
        rates["churn_rate_percent"]
    )

    ax.set_title(f"Churn Rate by {feature.title()}")
    ax.set_ylabel("Churn Rate (%)")
    ax.tick_params(axis="x", rotation=30)

fig.suptitle("Categorical Feature Analysis", fontsize=15)
plt.tight_layout()
plt.savefig(FIGURE_DIR / "categorical_churn_rates.png", dpi=160)
plt.close()

categorical_summary = pd.DataFrame(categorical_rows)
categorical_summary.to_csv(
    OUTPUT_DIR / "categorical_churn_rates.csv",
    index=False
)

# 5. Numerical correlations
correlations = (
    df[NUMERIC_FEATURES + [TARGET]]
    .corr()[TARGET]
    .drop(TARGET)
    .sort_values(ascending=False)
)

correlations.to_csv(OUTPUT_DIR / "numeric_churn_correlations.csv")

fig, ax = plt.subplots(figsize=(9, 5))

ax.barh(correlations.index, correlations.values)
ax.set_title("Numerical Feature Correlation with Churn")
ax.set_xlabel("Correlation")
ax.invert_yaxis()

plt.tight_layout()
plt.savefig(FIGURE_DIR / "numeric_churn_correlations.png", dpi=160)
plt.close()

# 6. Churn rates across numerical feature deciles
decile_rows = []

fig, axes = plt.subplots(2, 3, figsize=(16, 9))

for feature, ax in zip(NUMERIC_FEATURES, axes.flatten()):
    deciles = pd.qcut(
        df[feature],
        q=10,
        labels=False,
        duplicates="drop"
    )

    grouped = pd.DataFrame({
        "decile": deciles,
        TARGET: df[TARGET]
    }).groupby("decile", observed=True)[TARGET].agg(
        ["count", "mean"]
    )

    grouped["churn_rate_percent"] = grouped["mean"] * 100

    for decile, row in grouped.iterrows():
        decile_rows.append({
            "Feature": feature,
            "Decile": int(decile) + 1,
            "Customers": row["count"],
            "Churn_Rate_Percent": row["churn_rate_percent"]
        })

    ax.plot(
        grouped.index + 1,
        grouped["churn_rate_percent"],
        marker="o"
    )

    ax.set_title(f"Churn Rate by {feature.replace('_', ' ').title()}")
    ax.set_xlabel("Feature Decile (Low to High)")
    ax.set_ylabel("Churn Rate (%)")
    ax.set_xticks(range(1, len(grouped) + 1))

fig.suptitle("Customer Churn Across Numerical Feature Deciles", fontsize=15)
plt.tight_layout()
plt.savefig(FIGURE_DIR / "decile_churn_analysis.png", dpi=160)
plt.close()

decile_summary = pd.DataFrame(decile_rows)
decile_summary.to_csv(
    OUTPUT_DIR / "decile_churn_analysis.csv",
    index=False
)

print("\n========== TOP NUMERICAL CORRELATIONS ==========")
print(correlations.round(4))

print("\n========== GENERATED FILES ==========")

for path in sorted(OUTPUT_DIR.glob("*.csv")):
    print(path)

for path in sorted(FIGURE_DIR.glob("*.png")):
    print(path)

print("\nEDA completed successfully!")
