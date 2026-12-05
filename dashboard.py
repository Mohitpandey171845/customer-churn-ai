import streamlit as st
import requests
import pandas as pd
from model_metrics import model_metrics, confusion_matrix

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)
# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("📊 Churn AI")
st.sidebar.caption("Customer Intelligence Dashboard")

st.sidebar.divider()

st.sidebar.subheader("Navigation")

st.sidebar.markdown(
    """
    - [🏠 Home](#home)
    - [📈 Customer Analytics](#customer-analytics)
    - [🎯 Model Performance](#model-performance)
    - [📊 Confusion Matrix](#confusion-matrix)
    - [📋 Prediction History](#prediction-history)
    - [🔍 Customer Prediction](#customer-prediction)
    """
)

st.sidebar.divider()

st.sidebar.info(
    "AI-powered telecom customer churn prediction system."
)

st.sidebar.caption("Built with Python, Streamlit & FastAPI")

st.markdown('<div id="home"></div>', unsafe_allow_html=True)
# Dashboard heading
st.title("📊 AI-Powered Customer Churn Prediction")
st.write("Predict whether a telecom customer is likely to leave.")

st.markdown('<div id="customer-analytics"></div>', unsafe_allow_html=True)
# ==========================================
# 2. CUSTOMER ANALYTICS DASHBOARD
# ==========================================

st.header("📈 Customer Analytics")

# Load cleaned dataset
df = pd.read_csv("data/cleaned_customer_churn.csv")

# Calculate metrics
total_customers = len(df)
churned_customers = (df["Churn"] == "Yes").sum()
churn_rate = (churned_customers / total_customers) * 100
average_monthly_charges = df["MonthlyCharges"].mean()

# ==========================================
# PROFESSIONAL KPI CARDS
# ==========================================

col1, col2, col3, col4 = st.columns(4)

with col1:
    with st.container(border=True):
        st.metric(
            "👥 Total Customers",
            f"{total_customers:,}"
        )

with col2:
    with st.container(border=True):
        st.metric(
            "📉 Churned Customers",
            f"{churned_customers:,}"
        )

with col3:
    with st.container(border=True):
        st.metric(
            "📊 Churn Rate",
            f"{churn_rate:.2f}%"
        )

with col4:
    with st.container(border=True):
        st.metric(
            "💰 Avg. Monthly Charges",
            f"${average_monthly_charges:.2f}"
        )
st.divider()

# First row: Two charts side by side
chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    st.subheader("1. Customer Churn Distribution")

    churn_distribution = (
        df["Churn"].value_counts().to_frame("Customers")
    )

    st.bar_chart(churn_distribution)

with chart_col2:
    st.subheader("2. Churn by Contract Type")

    contract_analysis = (
        df.groupby(["Contract", "Churn"])
        .size()
        .unstack(fill_value=0)
    )

    st.bar_chart(contract_analysis)

# Second row: Full-width chart
st.subheader("3. Average Monthly Charges by Churn Status")

monthly_analysis = (
    df.groupby("Churn")["MonthlyCharges"]
    .mean()
    .to_frame("Average Monthly Charges")
)

st.bar_chart(monthly_analysis)

st.markdown('<div id="model-performance"></div>', unsafe_allow_html=True)

# ==========================================
# 3. MODEL PERFORMANCE DASHBOARD
# ==========================================

st.divider()
st.header("🎯 Model Performance")

col1, col2, col3, col4, col5 = st.columns(5)

col1.metric(
    "Accuracy",
    f"{model_metrics['Accuracy'] * 100:.2f}%"
)

col2.metric(
    "Precision",
    f"{model_metrics['Precision'] * 100:.2f}%"
)

col3.metric(
    "Recall",
    f"{model_metrics['Recall'] * 100:.2f}%"
)

col4.metric(
    "F1-Score",
    f"{model_metrics['F1-Score'] * 100:.2f}%"
)

col5.metric(
    "ROC-AUC",
    f"{model_metrics['ROC-AUC'] * 100:.2f}%"
)

st.markdown('<div id="confusion-matrix"></div>', unsafe_allow_html=True)
# ==========================================
# 4. CONFUSION MATRIX
# ==========================================

st.subheader("📊 Confusion Matrix")

cm_df = pd.DataFrame(
    confusion_matrix,
    index=["Actual: No", "Actual: Yes"],
    columns=["Predicted: No", "Predicted: Yes"]
)

st.write("Rows represent actual values; columns represent predictions.")

st.dataframe(
    cm_df,
    use_container_width=True
)

st.markdown('<div id="prediction-history"></div>', unsafe_allow_html=True)
# ==========================================
# 3. PREDICTION HISTORY
# ==========================================

# Initialize prediction history
if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

st.divider()
st.header("📋 Prediction History")

if st.session_state.prediction_history:

    history_df = pd.DataFrame(
        st.session_state.prediction_history
    )

    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True
    )

    # Clear prediction history
    if st.button("🗑️ Clear Prediction History"):

        st.session_state.prediction_history.clear()

        st.rerun()

else:
    st.info("No predictions made yet.")

st.divider()


st.markdown('<div id="customer-prediction"></div>', unsafe_allow_html=True)
# ==========================================
# 4. CUSTOMER INFORMATION FORM
# ==========================================

st.subheader("Enter Customer Details")

with st.form("customer_form"):

    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior = st.selectbox("Senior Citizen", [0, 1])
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["Yes", "No"])

        tenure = st.number_input(
            "Tenure (months)",
            min_value=0,
            max_value=72,
            value=2
        )

        phone = st.selectbox("Phone Service", ["Yes", "No"])

        multiple = st.selectbox(
            "Multiple Lines",
            ["No", "Yes", "No phone service"]
        )

        internet = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )

        security = st.selectbox(
            "Online Security",
            ["Yes", "No", "No internet service"]
        )

        backup = st.selectbox(
            "Online Backup",
            ["Yes", "No", "No internet service"]
        )

    with col2:
        protection = st.selectbox(
            "Device Protection",
            ["Yes", "No", "No internet service"]
        )

        support = st.selectbox(
            "Tech Support",
            ["Yes", "No", "No internet service"]
        )

        tv = st.selectbox(
            "Streaming TV",
            ["Yes", "No", "No internet service"]
        )

        movies = st.selectbox(
            "Streaming Movies",
            ["Yes", "No", "No internet service"]
        )

        contract = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"]
        )

        paperless = st.selectbox(
            "Paperless Billing",
            ["Yes", "No"]
        )

        payment = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

        monthly = st.number_input(
            "Monthly Charges",
            min_value=0.0,
            value=70.70
        )

        total = st.number_input(
            "Total Charges",
            min_value=0.0,
            value=151.65
        )

    submitted = st.form_submit_button(
        "🔍 Predict Customer Churn",
        use_container_width=True
    )


# ==========================================
# 5. SEND CUSTOMER DATA TO FASTAPI
# ==========================================

if submitted:

    customer = {
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple,
        "InternetService": internet,
        "OnlineSecurity": security,
        "OnlineBackup": backup,
        "DeviceProtection": protection,
        "TechSupport": support,
        "StreamingTV": tv,
        "StreamingMovies": movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total
    }

    try:
        response = requests.post(
            "http://127.0.0.1:8000/predict",
            json=customer,
            timeout=10
        )

        response.raise_for_status()

        # Get prediction result
        result = response.json()

        # Save prediction in history
        st.session_state.prediction_history.append({
            "Prediction": result["prediction"],
            "Churn Probability": (
                f'{result["churn_probability"]}%'
            ),
            "Contract": customer["Contract"],
            "Monthly Charges": customer["MonthlyCharges"]
        })

      
        # ==========================================
        # PROFESSIONAL PREDICTION RESULT
        # ==========================================

        st.divider()
        st.header("🔍 Customer Prediction Result")

        with st.container(border=True):

            result_col1, result_col2 = st.columns(2)

            with result_col1:
                st.metric(
                    "Churn Probability",
                    f'{result["churn_probability"]}%'
                )

            with result_col2:
                st.metric(
                    "Predicted Churn",
                    result["prediction"]
                )

            if result["prediction"] == "Yes":
                st.error(
                    "⚠️ High Churn Risk: Customer may leave."
                )
            else:
                st.success(
                    "✅ Low Churn Risk: Customer likely to stay."
                )

            st.info(result["message"])


    except requests.exceptions.RequestException as error:
        st.error(
            "Could not connect to the prediction API. "
            "Please check whether FastAPI is running."
        )

        st.caption(str(error))
