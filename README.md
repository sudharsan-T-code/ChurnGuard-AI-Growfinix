# ChurnGuard AI
### Customer Churn Prediction | Growfinix Machine Learning Internship

ChurnGuard AI is a machine learning application that estimates customer churn using behavioural information. It combines a Scikit-learn prediction pipeline with an interactive Streamlit dashboard.

## Project Overview

Customer churn is an important challenge for businesses that depend on recurring customer relationships.

This project explores whether customer tenure, purchase recency and support activity can help identify customers with a higher likelihood of churn.

The project uses a dataset containing 200,000 e-commerce customer records.

## Application Features

- Interactive customer information form.
- Machine learning-based churn prediction.
- Estimated churn score.
- Configurable decision threshold.
- Individual feature contribution explanations.
- Model performance dashboard.
- Lightweight prediction pipeline.

## Machine Learning Methodology

### Dataset

| Property | Value |
|---|---:|
| Records | 200,000 |
| Original columns | 11 |
| Target | churn |
| Non-churn customers | 125,573 |
| Churn customers | 74,427 |
| Churn percentage | 37.21% |
| Missing values | 0 |
| Duplicate rows | 0 |

The target variable is binary:

- 0 = Not Churned
- 1 = Churned

### Feature Selection

The final model uses three behavioural features:

| Feature | Description |
|---|---|
| tenure_months | Customer relationship duration |
| last_purchase_days_ago | Days elapsed since the last purchase |
| support_tickets | Number of customer support tickets |

The customer ID is excluded because it is an identifier rather than a behavioural predictor.

### Models Explored

- Logistic Regression
- Random Forest
- XGBoost
- Extra Trees
- HistGradientBoosting
- Dummy Classifier

Logistic Regression with balanced class weights was selected as the final model candidate.

### Final Model

- Algorithm: Logistic Regression
- Preprocessing: Median imputation and StandardScaler
- Class weighting: Balanced
- Validation methodology: 5-fold Stratified Cross-Validation
- Selected decision threshold: 0.39409

## Model Evaluation

The following metrics were obtained from five-fold out-of-fold predictions across the 200,000 records.

| Metric | Result |
|---|---:|
| Accuracy | 62.82% |
| Precision | 50.04% |
| Recall | 63.10% |
| F1-score | 55.81% |
| Balanced Accuracy | 62.88% |
| ROC-AUC | 67.98% |
| PR-AUC | 53.65% |

The decision threshold was selected by maximizing F1-score on the pooled out-of-fold predictions. The resulting optimized F1-score was 58.35%.

This threshold optimization result is not an independent estimate of generalization performance.

## Model Explainability

The final Logistic Regression model has the following standardized coefficients:

| Feature | Coefficient |
|---|---:|
| last_purchase_days_ago | +0.53343 |
| support_tickets | +0.34373 |
| tenure_months | -0.27388 |

Positive coefficients increase the predicted churn log-odds as the feature increases, while negative coefficients decrease them, holding the other features constant.

These are model relationships, not causal effects.

## Technology Stack

- Python 3.14
- NumPy
- Pandas
- SciPy
- Scikit-learn
- XGBoost
- Imbalanced-learn
- Matplotlib
- Seaborn
- Joblib
- Streamlit

## Project Structure

```text
ChurnGuard-AI/
|
|-- app.py
|-- README.md
|-- requirements.txt
|-- requirements-dev.txt
|-- .gitignore
|
|-- data/
|   |-- raw/
|   |-- processed/
|
|-- models/
|   |-- final_churn_pipeline.joblib
|   |-- final_model_metadata.json
|
|-- notebooks/
|
|-- results/
|   |-- eda/
|   |-- figures/
|   |-- cross_validation_summary.csv
|   |-- cross_validation_fold_results.csv
|   |-- final_cross_validation_metrics.json
|   |-- final_model_coefficients.csv
|   |-- advanced_model_comparison_validation.csv
|   |-- feature_ablation_validation.csv
|
|-- screenshots/
|
|-- src/
    |-- validate_dataset.py
    |-- eda.py
    |-- train_models.py
    |-- advanced_models.py
    |-- feature_ablation.py
    |-- cross_validate_candidates.py
    |-- build_final_model.py
    |-- feature_importance.py
    |-- threshold_diagnostics.py
```
