import streamlit as st
import requests
import pandas as pd
from model_metrics import model_metrics, confusion_matrix

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------
st.set_page_config(
    page_title="ChurnIQ | Customer Intelligence",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_URL = "https://customer-churn-ai-c0xb.onrender.com/predict"

# --------------------------------------------------
# 2. DESIGN SYSTEM
# --------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

    :root {
        --ink: #172642;
        --muted: #71809a;
        --blue: #4169e1;
        --teal: #16a69a;
        --canvas: #f4f7fc;
        --surface: #ffffff;
        --line: #e5ebf4;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background: var(--canvas);
        color: var(--ink);
    }

    [data-testid="stHeader"] {
        background: rgba(244,247,252,.96);
    }

    [data-testid="stSidebar"] {
        background: #14213d;
        border-right: 0;
    }

    [data-testid="stSidebar"] * {
        color: #edf3ff !important;
    }

    [data-testid="stSidebar"] a {
        color: #d2ddf5 !important;
        text-decoration: none !important;
        font-weight: 600;
    }

    [data-testid="stSidebar"] hr {
        border-color: rgba(255,255,255,.15);
    }

    .block-container {
        max-width: 1700px;
        padding: 2rem clamp(1.25rem, 3vw, 3.25rem) 3rem;
    }

    h1, h2, h3 {
        font-family: 'Manrope', sans-serif !important;
        color: var(--ink) !important;
        letter-spacing: -.035em;
    }

    h1 { font-weight: 800 !important; }
    h2, h3 { font-weight: 700 !important; }

    p, label, [data-testid="stCaptionContainer"] {
        color: var(--muted);
    }

    .brand-mark {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 8px 0 22px;
    }

    .brand-icon {
        width: 44px;
        height: 44px;
        display: grid;
        place-items: center;
        border-radius: 14px;
        background: linear-gradient(135deg, #5d83f5, #24b6b0);
        color: white;
        font-size: 23px;
        box-shadow: 0 8px 20px rgba(65,105,225,.28);
    }

    .brand-name {
        color: white;
        font: 800 20px 'Manrope', sans-serif;
        line-height: 1.1;
    }

    .brand-subtitle {
        color: #aebdd8;
        font-size: 10px;
        letter-spacing: .08em;
        margin-top: 5px;
    }

    .hero {
        background: linear-gradient(115deg, #172b55 0%, #294d9e 58%, #277e91 100%);
        padding: clamp(25px, 3vw, 38px);
        border-radius: 22px;
        color: white;
        margin: 0 0 30px;
        box-shadow: 0 14px 35px rgba(32,66,130,.15);
        position: relative;
        overflow: hidden;
    }

    .hero:after {
        content: "";
        position: absolute;
        width: 250px;
        height: 250px;
        border-radius: 50%;
        border: 1px solid rgba(255,255,255,.14);
        right: -65px;
        top: -115px;
        box-shadow: 0 0 0 28px rgba(255,255,255,.035),
                    0 0 0 58px rgba(255,255,255,.025);
    }

    .hero-kicker {
        color: #c5d7ff;
        text-transform: uppercase;
        letter-spacing: .13em;
        font-size: 11px;
        font-weight: 700;
        margin-bottom: 10px;
    }

    .hero-title {
        color: white;
        font: 800 clamp(25px, 3vw, 36px) 'Manrope', sans-serif;
        letter-spacing: -.04em;
        line-height: 1.2;
        margin-bottom: 10px;
    }

    .hero-copy {
        color: #e0eaff;
        font-size: 14px;
        max-width: 720px;
        line-height: 1.65;
        margin: 0;
    }

    .section-heading {
        margin: 28px 0 4px;
        color: var(--ink);
        font: 750 21px 'Manrope', sans-serif;
        letter-spacing: -.025em;
    }

    .section-caption {
        color: var(--muted);
        font-size: 12px;
        margin-bottom: 16px;
    }

    .kpi-card {
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: 17px;
        padding: 19px 20px;
        box-shadow: 0 5px 18px rgba(28,48,86,.045);
        min-height: 126px;
    }

    .kpi-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 13px;
    }

    .kpi-label {
        color: #74819a;
        font-size: 12px;
        font-weight: 600;
    }

    .kpi-icon {
        width: 34px;
        height: 34px;
        display: grid;
        place-items: center;
        border-radius: 11px;
        background: #edf2ff;
        color: #4169e1;
        font-size: 16px;
    }

    .kpi-value {
        color: #182844;
        font: 800 27px 'Manrope', sans-serif;
        letter-spacing: -.04em;
        line-height: 1.15;
    }

    .kpi-note {
        color: #8995a9;
        font-size: 11px;
        margin-top: 7px;
    }

    div[data-testid="stVerticalBlockBorderWrapper"] {
        border-color: var(--line) !important;
        border-radius: 17px !important;
        background: white;
    }

    div[data-testid="stForm"] {
        background: white;
        border: 1px solid var(--line);
        border-radius: 18px;
        padding: clamp(16px, 2vw, 25px);
    }

    .stButton > button, .stFormSubmitButton > button {
        border: 0;
        border-radius: 11px;
        background: linear-gradient(100deg, #4169e1, #347fc5);
        color: white;
        font-weight: 700;
        min-height: 44px;
        box-shadow: 0 6px 14px rgba(65,105,225,.18);
    }

    .stButton > button:hover, .stFormSubmitButton > button:hover {
        color: white;
        border: 0;
        background: linear-gradient(100deg, #3158cf, #236fae);
    }

    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid var(--line);
        padding: 17px;
        border-radius: 15px;
        box-shadow: 0 4px 14px rgba(28,48,86,.035);
        min-height: 105px;
    }

    div[data-testid="stMetricLabel"] {
        color: #74819a;
    }

    div[data-testid="stMetricValue"] {
        color: #1c2c49;
        font-family: 'Manrope', sans-serif;
        font-weight: 800;
    }

    .result-card {
        background: white;
        border: 1px solid var(--line);
        border-radius: 19px;
        padding: 25px;
        box-shadow: 0 8px 24px rgba(28,48,86,.06);
        margin-top: 14px;
    }

    .result-eyebrow {
        color: #7c8aa2;
        font-size: 11px;
        text-transform: uppercase;
        letter-spacing: .12em;
        font-weight: 700;
    }

    .result-value {
        color: #172b50;
        font: 800 38px 'Manrope', sans-serif;
        letter-spacing: -.04em;
        margin: 6px 0;
    }

    .risk-pill {
        display: inline-block;
        padding: 7px 12px;
        border-radius: 100px;
        font-size: 12px;
        font-weight: 700;
        margin-top: 8px;
    }

    .risk-high {
        color: #b42335;
        background: #fff0f1;
    }

    .risk-low {
        color: #087d68;
        background: #e8f8f3;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid var(--line);
        border-radius: 12px;
        overflow: hidden;
    }

    [data-testid="stAlert"] {
        border-radius: 12px;
    }

    hr {
        border-color: var(--line);
        margin: 27px 0;
    }

    @media (max-width: 900px) {
        .block-container {
            padding: 1.25rem 1rem 2rem;
        }
        .hero {
            padding: 24px;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------
# 3. SIDEBAR
# --------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="brand-mark">
            <div class="brand-icon">✦</div>
            <div>
                <div class="brand-name">ChurnIQ</div>
                <div class="brand-subtitle">CUSTOMER INTELLIGENCE</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.markdown("**WORKSPACE**")
    st.markdown(
        """
        <div style="line-height:2.7; font-size:13px;">
        <a href="#overview">⌂ &nbsp; Overview</a><br>
        <a href="#analytics">▥ &nbsp; Customer analytics</a><br>
        <a href="#model">◈ &nbsp; Model performance</a><br>
        <a href="#history">◷ &nbsp; Prediction history</a><br>
        <a href="#predict">✧ &nbsp; Churn prediction</a>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.markdown(
        """
        <div style="background:rgba(255,255,255,.08); padding:15px; border-radius:13px;">
            <div style="font-size:12px; font-weight:700; color:#fff;">AI-powered insights</div>
            <div style="font-size:11px; color:#b8c8e4; line-height:1.6; margin-top:7px;">
                Understand customer behaviour and identify potential churn risks.
            </div>
        </div>
        <div style="color:#91a4c7; font-size:10px; margin-top:18px;">
            Built with ❤️
        </div>
        """,
        unsafe_allow_html=True,
    )

# --------------------------------------------------
# 4. LOAD DATA
# --------------------------------------------------
try:
    df = pd.read_csv("data/cleaned_customer_churn.csv")
except FileNotFoundError:
    st.error(
        "Dataset not found. Make sure data/cleaned_customer_churn.csv "
        "exists in your project folder."
    )
    st.stop()

required_columns = {"Churn", "MonthlyCharges", "Contract"}
if not required_columns.issubset(df.columns):
    st.error("The cleaned dataset is missing one or more required columns.")
    st.stop()

total_customers = len(df)
churned_customers = int((df["Churn"] == "Yes").sum())
churn_rate = (churned_customers / total_customers * 100) if total_customers else 0
average_monthly_charges = float(df["MonthlyCharges"].mean())

# --------------------------------------------------
# 5. HERO
# --------------------------------------------------
st.markdown('<div id="overview"></div>', unsafe_allow_html=True)
st.markdown(
    """
    <div class="hero">
        <div class="hero-kicker">CUSTOMER RETENTION · INTELLIGENCE OVERVIEW</div>
        <div class="hero-title">Know your customers. Predict what comes next.</div>
        <p class="hero-copy">
            Explore customer behaviour, understand churn patterns, and estimate
            the likelihood of a customer leaving with machine learning.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------
# 6. CUSTOMER ANALYTICS
# --------------------------------------------------
st.markdown('<div id="analytics"></div>', unsafe_allow_html=True)
st.markdown('<div class="section-heading">▥ Customer analytics</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-caption">A snapshot of customer activity across the telecom dataset.</div>',
    unsafe_allow_html=True,
)

kpis = [
    ("Total customers", f"{total_customers:,}", "Complete customer records", "♟"),
    ("Churned customers", f"{churned_customers:,}", "Customers marked as churned", "↗"),
    ("Overall churn rate", f"{churn_rate:.2f}%", "Share of customers who left", "◉"),
    ("Average monthly charge", f"${average_monthly_charges:.2f}", "Average monthly billing", "$"),
]

kpi_cols = st.columns(4, gap="medium")
for col, (label, value, note, icon) in zip(kpi_cols, kpis):
    with col:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-top">
                    <div class="kpi-label">{label}</div>
                    <div class="kpi-icon">{icon}</div>
                </div>
                <div class="kpi-value">{value}</div>
                <div class="kpi-note">{note}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown("<br>", unsafe_allow_html=True)
chart_left, chart_right = st.columns(2, gap="large")

with chart_left:
    with st.container(border=True):
        st.markdown("**Customer churn distribution**")
        st.caption("Number of customers by churn status")
        churn_distribution = (
            df["Churn"].value_counts()
            .reindex(["No", "Yes"], fill_value=0)
            .rename(index={"No": "Stayed", "Yes": "Churned"})
            .to_frame("Customers")
        )
        st.bar_chart(churn_distribution, color="#5279e8", height=310)

with chart_right:
    with st.container(border=True):
        st.markdown("**Churn by contract type**")
        st.caption("Customer counts split by contract and churn status")
        contract_analysis = (
            df.groupby(["Contract", "Churn"])
            .size()
            .unstack(fill_value=0)
            .reindex(columns=["No", "Yes"], fill_value=0)
        )
        contract_analysis.columns = ["Stayed", "Churned"]
        st.bar_chart(
            contract_analysis,
            color=["#9bb5f5", "#18a99d"],
            height=310,
        )

with st.container(border=True):
    st.markdown("**Average monthly charges by churn status**")
    st.caption("Compare average monthly billing for customers who stayed and churned")
    monthly_analysis = (
        df.groupby("Churn")["MonthlyCharges"]
        .mean()
        .reindex(["No", "Yes"])
        .rename(index={"No": "Stayed", "Yes": "Churned"})
        .to_frame("Average monthly charges ($)")
    )
    st.bar_chart(monthly_analysis, color="#18a99d", height=290)

# --------------------------------------------------
# 7. MODEL PERFORMANCE
# --------------------------------------------------
st.markdown('<div id="model"></div>', unsafe_allow_html=True)
st.markdown('<div class="section-heading">◈ Model performance</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-caption">Evaluation results from the held-out test dataset.</div>',
    unsafe_allow_html=True,
)

metric_items = [
    ("Accuracy", model_metrics["Accuracy"]),
    ("Precision", model_metrics["Precision"]),
    ("Recall", model_metrics["Recall"]),
    ("F1-score", model_metrics["F1-Score"]),
    ("ROC-AUC", model_metrics["ROC-AUC"]),
]
metric_cols = st.columns(5, gap="small")
for col, (label, value) in zip(metric_cols, metric_items):
    with col:
        col.metric(label, f"{value * 100:.2f}%")

with st.container(border=True):
    st.markdown("**Confusion matrix**")
    st.caption("Rows show actual customer outcomes; columns show model predictions.")
    cm_df = pd.DataFrame(
        confusion_matrix,
        index=["Actual · Stayed", "Actual · Churned"],
        columns=["Predicted · Stayed", "Predicted · Churned"],
    )
    styled_cm = cm_df.style.background_gradient(cmap="Blues", axis=None)
    st.dataframe(styled_cm, use_container_width=True)

# --------------------------------------------------
# 8. PREDICTION HISTORY
# --------------------------------------------------
if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

st.markdown('<div id="history"></div>', unsafe_allow_html=True)
st.markdown('<div class="section-heading">◷ Prediction history</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-caption">Predictions made during this browser session.</div>',
    unsafe_allow_html=True,
)

if st.session_state.prediction_history:
    history_df = pd.DataFrame(st.session_state.prediction_history)
    hist_col, clear_col = st.columns([5, 1])
    with hist_col:
        st.dataframe(history_df, use_container_width=True, hide_index=True)
    with clear_col:
        if st.button("Clear history", use_container_width=True):
            st.session_state.prediction_history.clear()
            st.rerun()
else:
    st.info("No predictions yet. Submit a customer profile below to create your first prediction.")

# --------------------------------------------------
# 9. CUSTOMER PREDICTION FORM
# --------------------------------------------------
st.markdown('<div id="predict"></div>', unsafe_allow_html=True)
st.markdown('<div class="section-heading">✧ Predict customer churn</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-caption">Enter a customer profile to estimate their churn probability.</div>',
    unsafe_allow_html=True,
)

with st.form("customer_form"):
    st.markdown("**01 · Customer profile**")
    profile_cols = st.columns(3, gap="large")
    with profile_cols[0]:
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior = st.selectbox(
            "Senior citizen", [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No",
        )
        partner = st.selectbox("Partner", ["Yes", "No"])
    with profile_cols[1]:
        dependents = st.selectbox("Dependents", ["Yes", "No"])
        tenure = st.number_input("Tenure (months)", min_value=0, max_value=72, value=2)
        phone = st.selectbox("Phone service", ["Yes", "No"])
    with profile_cols[2]:
        multiple = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
        internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])

    st.markdown("---")
    st.markdown("**02 · Services and subscription**")
    service_cols = st.columns(3, gap="large")
    with service_cols[0]:
        security = st.selectbox("Online security", ["Yes", "No", "No internet service"])
        backup = st.selectbox("Online backup", ["Yes", "No", "No internet service"])
        protection = st.selectbox("Device protection", ["Yes", "No", "No internet service"])
    with service_cols[1]:
        support = st.selectbox("Tech support", ["Yes", "No", "No internet service"])
        tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
        movies = st.selectbox("Streaming movies", ["Yes", "No", "No internet service"])
    with service_cols[2]:
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless = st.selectbox("Paperless billing", ["Yes", "No"])
        payment = st.selectbox(
            "Payment method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )

    st.markdown("---")
    st.markdown("**03 · Billing information**")
    billing_cols = st.columns(2, gap="large")
    with billing_cols[0]:
        monthly = st.number_input(
            "Monthly charges ($)", min_value=0.0, value=70.70, step=1.0
        )
    with billing_cols[1]:
        total = st.number_input(
            "Total charges ($)", min_value=0.0, value=151.65, step=1.0
        )

    submitted = st.form_submit_button(
        "✧  Analyze churn risk",
        use_container_width=True,
    )

# --------------------------------------------------
# 10. SEND DATA TO FASTAPI AND DISPLAY RESULT
# --------------------------------------------------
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
        "TotalCharges": total,
    }

    try:
        with st.spinner("Analyzing customer profile..."):
            response = requests.post(API_URL, json=customer, timeout=15)
            response.raise_for_status()
            result = response.json()

        probability = float(result["churn_probability"])
        is_high_risk = result["prediction"] == "Yes"

        st.session_state.prediction_history.append(
            {
                "Prediction": result["prediction"],
                "Churn Probability": f"{probability:.2f}%",
                "Contract": customer["Contract"],
                "Monthly Charges": f"${customer['MonthlyCharges']:.2f}",
            }
        )

        st.markdown(
            '<div class="section-heading">Prediction result</div>',
            unsafe_allow_html=True,
        )
        risk_class = "risk-high" if is_high_risk else "risk-low"
        risk_label = "HIGH CHURN RISK" if is_high_risk else "LOW CHURN RISK"
        risk_message = (
            "The model predicts this customer may leave."
            if is_high_risk
            else "The model predicts this customer is likely to stay."
        )

        result_left, result_right = st.columns([2, 1], gap="large")
        with result_left:
            st.markdown(
                f"""
                <div class="result-card">
                    <div class="result-eyebrow">Estimated churn probability</div>
                    <div class="result-value">{probability:.2f}%</div>
                    <div class="risk-pill {risk_class}">{risk_label}</div>
                    <p style="color:#71809a; font-size:14px; margin-top:14px; margin-bottom:0;">
                        {risk_message}
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(min(max(probability / 100, 0.0), 1.0))
        with result_right:
            with st.container(border=True):
                st.markdown("**Customer summary**")
                st.metric("Contract", customer["Contract"])
                st.metric("Monthly charges", f"${customer['MonthlyCharges']:.2f}")
                st.metric("Tenure", f"{customer['tenure']} months")

        st.caption(
            "This is a machine-learning estimate based on the supplied customer details, "
            "not a guarantee of future behaviour."
        )

    except requests.exceptions.RequestException as error:
        st.error(
            "Could not connect to the prediction API. Check that FastAPI is running "
            "in another terminal with: uvicorn app:app --reload"
        )
        st.caption(str(error))
    except (KeyError, TypeError, ValueError) as error:
        st.error("The API returned an unexpected response. Please check app.py.")
        st.caption(str(error))

# --------------------------------------------------
# 11. FOOTER
# --------------------------------------------------
st.markdown("---")
st.markdown(
    """
    <div style="text-align:center; color:#93a0b4; font-size:11px; padding:10px 0 2px;">
        ChurnIQ · AI-Powered Customer Churn Prediction · Built with ❤️
    </div>
    """,
    unsafe_allow_html=True,
)
