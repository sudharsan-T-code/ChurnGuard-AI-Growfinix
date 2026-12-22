import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


# =====================================================
# CONFIGURATION
# =====================================================

ROOT = Path(__file__).resolve().parent

MODEL_PATH = ROOT / "models" / "final_churn_pipeline.joblib"
METADATA_PATH = ROOT / "models" / "final_model_metadata.json"
METRICS_PATH = ROOT / "results" / "final_cross_validation_metrics.json"

FEATURES = [
    "tenure_months",
    "last_purchase_days_ago",
    "support_tickets"
]


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="ChurnGuard AI | Customer Churn Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown("""
<style>
    .main-title {
        font-size: 2.5rem;
        font-weight: 800;
        margin-bottom: 0;
    }

    .subtitle {
        font-size: 1.05rem;
        color: #9ca3af;
        margin-bottom: 25px;
    }

    .section-title {
        font-size: 1.3rem;
        font-weight: 700;
        margin-top: 15px;
    }

    .result-box {
        padding: 22px;
        border-radius: 12px;
        background-color: rgba(128, 128, 128, 0.10);
        border: 1px solid rgba(128, 128, 128, 0.25);
    }

    .footer {
        text-align: center;
        color: #9ca3af;
        font-size: 0.85rem;
        padding: 25px;
    }
</style>
""", unsafe_allow_html=True)


# =====================================================
# LOAD MODEL AND METADATA
# =====================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metadata():

    with open(METADATA_PATH) as file:
        return json.load(file)


@st.cache_data
def load_metrics():

    with open(METRICS_PATH) as file:
        return json.load(file)


try:
    model = load_model()
    metadata = load_metadata()
    metrics = load_metrics()

except Exception as error:
    st.error(f"Unable to initialize the application: {error}")
    st.stop()


THRESHOLD = float(metadata["threshold"])


# =====================================================
# HEADER
# =====================================================

st.markdown(
    '<div class="main-title">📊 ChurnGuard AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Machine Learning Powered Customer Churn Prediction'
    '</div>',
    unsafe_allow_html=True
)

st.divider()

st.write(
    "Analyze customer behaviour and estimate the likelihood "
    "of customer churn using a Logistic Regression model."
)


# =====================================================
# SIDEBAR
# =====================================================

st.sidebar.title("⚙️ Customer Information")

st.sidebar.write(
    "Enter the customer's behavioural information below."
)

with st.sidebar.form("customer_form"):

    tenure = st.number_input(
        "Customer Tenure (Months)",
        min_value=1,
        max_value=119,
        value=24,
        step=1,
        help="How long the customer has been associated with the business."
    )

    last_purchase = st.number_input(
        "Days Since Last Purchase",
        min_value=0,
        max_value=729,
        value=180,
        step=1,
        help="Number of days since the customer's last purchase."
    )

    support_tickets = st.number_input(
        "Number of Support Tickets",
        min_value=0,
        max_value=49,
        value=10,
        step=1,
        help="Number of customer support tickets."
    )

    submitted = st.form_submit_button(
        "🔍 Predict Customer Churn",
        use_container_width=True
    )


# =====================================================
# MAIN PREDICTION SECTION
# =====================================================

st.markdown(
    '<div class="section-title">Customer Churn Analysis</div>',
    unsafe_allow_html=True
)

left, right = st.columns([1, 1])

with left:

    st.subheader("Customer Profile")

    st.write(f"**Tenure:** {tenure} months")
    st.write(f"**Last purchase:** {last_purchase} days ago")
    st.write(f"**Support tickets:** {support_tickets}")

    st.caption(
        "Input ranges follow the observed ranges in the training dataset."
    )

with right:

    st.subheader("Model Configuration")

    st.write("**Algorithm:** Logistic Regression")
    st.write("**Features:** 3 behavioural features")
    st.write("**Cross-validation:** 5-fold Stratified")
    st.write(f"**Decision threshold:** {THRESHOLD:.4f}")


# =====================================================
# PREDICTION
# =====================================================

if submitted:

    customer_data = pd.DataFrame(
        [[tenure, last_purchase, support_tickets]],
        columns=FEATURES
    )

    score = float(
        model.predict_proba(customer_data)[0, 1]
    )

    prediction = int(score >= THRESHOLD)

    st.divider()

    st.markdown(
        '<div class="section-title">Prediction Results</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Estimated Churn Score",
            f"{score * 100:.2f}%"
        )

    with col2:

        if prediction == 1:

            st.error(
                "⚠️ Predicted Status: CHURN"
            )

            st.write(
                "The model score meets or exceeds the configured "
                "churn decision threshold."
            )

        else:

            st.success(
                "✅ Predicted Status: NOT CHURN"
            )

            st.write(
                "The model score is below the configured "
                "churn decision threshold."
            )

    st.progress(min(max(score, 0.0), 1.0))

    st.caption(
        "The score is the Logistic Regression model's estimated "
        "positive-class probability. It has not been independently "
        "calibrated and should not be interpreted as a verified "
        "real-world churn probability."
    )


    # =================================================
    # FEATURE CONTRIBUTION EXPLANATION
    # =================================================

    st.divider()

    st.subheader("Understanding the Prediction")

    scaler = model.named_steps["scaler"]
    classifier = model.named_steps["classifier"]

    standardized_values = scaler.transform(customer_data)
    coefficients = classifier.coef_[0]

    contributions = standardized_values[0] * coefficients

    explanations = []

    for feature, value, contribution in zip(
        FEATURES,
        customer_data.iloc[0].tolist(),
        contributions
    ):

        if contribution > 0:
            direction = "Towards churn"
        elif contribution < 0:
            direction = "Away from churn"
        else:
            direction = "Neutral"

        explanations.append({
            "Feature": feature.replace("_", " ").title(),
            "Customer Value": value,
            "Direction": direction,
            "Contribution (Log-Odds)": round(
                float(contribution), 4
            )
        })

    explanation_df = pd.DataFrame(explanations)

    explanation_df = explanation_df.sort_values(
        "Contribution (Log-Odds)",
        ascending=False
    )

    st.dataframe(
        explanation_df,
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "Positive contributions push the model towards churn; "
        "negative contributions push it away from churn. "
        "These are model explanations, not causal conclusions."
    )


# =====================================================
# MODEL PERFORMANCE
# =====================================================

st.divider()

st.subheader("Model Performance")

st.caption(
    "Five-fold out-of-fold evaluation on the 200,000-record dataset."
)

default_metrics = metrics["default_threshold_metrics"]

metric1, metric2, metric3, metric4 = st.columns(4)

metric1.metric(
    "F1 Score",
    f"{default_metrics['f1_score'] * 100:.2f}%"
)

metric2.metric(
    "ROC-AUC",
    f"{default_metrics['roc_auc'] * 100:.2f}%"
)

metric3.metric(
    "PR-AUC",
    f"{default_metrics['average_precision'] * 100:.2f}%"
)

metric4.metric(
    "Balanced Accuracy",
    f"{default_metrics['balanced_accuracy'] * 100:.2f}%"
)


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.markdown("""
<div class="footer">
    <b>ChurnGuard AI</b><br>
    Customer Churn Prediction | Growfinix Machine Learning Internship<br>
    Built with Python, Scikit-learn and Streamlit
</div>
""", unsafe_allow_html=True)
