import streamlit as st
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)


# ============================================================
# CUSTOM DESIGN
# ============================================================

st.markdown("""
<style>

.main {
    background-color: #f5f7fb;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

.header {
    background: linear-gradient(135deg, #111827, #1e3a8a);
    padding: 30px;
    border-radius: 18px;
    color: white;
    margin-bottom: 25px;
}

.header h1 {
    font-size: 38px;
    margin-bottom: 8px;
}

.header p {
    font-size: 17px;
    color: #dbeafe;
}

.card {
    background-color: white;
    padding: 25px;
    border-radius: 18px;
    box-shadow: 0 4px 15px rgba(0,0,0,0.08);
    margin-bottom: 20px;
}

.result-fraud {
    background-color: #fee2e2;
    border: 2px solid #ef4444;
    padding: 30px;
    border-radius: 18px;
    text-align: center;
}

.result-safe {
    background-color: #dcfce7;
    border: 2px solid #22c55e;
    padding: 30px;
    border-radius: 18px;
    text-align: center;
}

.result-title {
    font-size: 30px;
    font-weight: bold;
}

.metric-card {
    background-color: white;
    padding: 20px;
    border-radius: 15px;
    text-align: center;
    box-shadow: 0 3px 12px rgba(0,0,0,0.07);
}

.footer {
    text-align: center;
    color: #6b7280;
    padding: 20px;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# TRAIN THE SAME MODEL FROM YOUR ORIGINAL CODE
# ============================================================

np.random.seed(42)

n = 2000

transaction_amount = np.random.randint(1, 5000, n)
transaction_time = np.random.randint(0, 24, n)
location_change = np.random.randint(0, 2, n)
international = np.random.randint(0, 2, n)
previous_fraud = np.random.randint(0, 2, n)
transactions_today = np.random.randint(1, 20, n)


fraud = (
    ((transaction_amount > 3000) & (international == 1)) |
    (location_change == 1) |
    ((transactions_today > 10) & (previous_fraud == 1))
).astype(int)


df = pd.DataFrame({
    "Transaction_Amount": transaction_amount,
    "Transaction_Time": transaction_time,
    "Location_Change": location_change,
    "International": international,
    "Previous_Fraud": previous_fraud,
    "Transactions_Today": transactions_today,
    "Fraud": fraud
})


X = df.drop("Fraud", axis=1)
y = df["Fraud"]


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)


# ============================================================
# HEADER
# ============================================================

st.markdown("""
<div class="header">

<h1>💳 Credit Card Fraud Detection</h1>

<p>
AI-powered transaction analysis using Random Forest Classification
</p>

</div>
""", unsafe_allow_html=True)


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("🛡️ Fraud Detection")

st.sidebar.info(
    """
This system analyzes transaction details and predicts whether
a credit card transaction is potentially fraudulent.

Model:
Random Forest Classifier
"""
)

st.sidebar.markdown("---")

st.sidebar.write("### 🔍 Risk Factors")

st.sidebar.write("💰 High transaction amount")
st.sidebar.write("🌍 International transaction")
st.sidebar.write("📍 Location change")
st.sidebar.write("🚨 Previous fraud history")
st.sidebar.write("📊 High daily transaction count")


# ============================================================
# INPUT SECTION
# ============================================================

st.markdown("""
<div class="card">

<h2>🔎 Analyze Transaction</h2>

<p>
Enter the transaction details below to check for potential fraud.
</p>

</div>
""", unsafe_allow_html=True)


col1, col2 = st.columns(2)


with col1:

    st.subheader("💰 Transaction Details")

    transaction_amount_input = st.number_input(
        "Transaction Amount",
        min_value=1,
        max_value=5000,
        value=1000,
        step=100
    )

    transaction_time_input = st.slider(
        "Transaction Time",
        min_value=0,
        max_value=23,
        value=12
    )

    transactions_today_input = st.number_input(
        "Transactions Today",
        min_value=1,
        max_value=20,
        value=5,
        step=1
    )


with col2:

    st.subheader("🛡️ Security Information")

    location_change_input = st.selectbox(
        "Location Changed?",
        ["No", "Yes"]
    )

    international_input = st.selectbox(
        "International Transaction?",
        ["No", "Yes"]
    )

    previous_fraud_input = st.selectbox(
        "Previous Fraud History?",
        ["No", "Yes"]
    )


# Convert Yes/No into 0/1

location_change_value = 1 if location_change_input == "Yes" else 0
international_value = 1 if international_input == "Yes" else 0
previous_fraud_value = 1 if previous_fraud_input == "Yes" else 0


# ============================================================
# TRANSACTION SUMMARY
# ============================================================

st.markdown("---")

st.subheader("📋 Transaction Summary")

m1, m2, m3, m4 = st.columns(4)


with m1:
    st.metric(
        "Amount",
        f"₹{transaction_amount_input:,}"
    )

with m2:
    st.metric(
        "Time",
        f"{transaction_time_input}:00"
    )

with m3:
    st.metric(
        "Daily Transactions",
        transactions_today_input
    )

with m4:
    if international_value:
        st.metric("Location", "International")
    else:
        st.metric("Location", "Domestic")


# ============================================================
# PREDICTION BUTTON
# ============================================================

st.markdown("")

predict_button = st.button(
    "🔍 ANALYZE TRANSACTION",
    use_container_width=True
)


# ============================================================
# PREDICTION
# ============================================================

if predict_button:

    new_transaction = pd.DataFrame({
        "Transaction_Amount": [transaction_amount_input],
        "Transaction_Time": [transaction_time_input],
        "Location_Change": [location_change_value],
        "International": [international_value],
        "Previous_Fraud": [previous_fraud_value],
        "Transactions_Today": [transactions_today_input]
    })


    prediction = model.predict(new_transaction)

    probability = model.predict_proba(new_transaction)[0]

    fraud_probability = probability[1] * 100


    st.markdown("---")

    st.subheader("🤖 AI Analysis Result")


    if prediction[0] == 1:

        st.markdown(f"""
        <div class="result-fraud">

        <div class="result-title">
        🚨 FRAUDULENT TRANSACTION DETECTED
        </div>

        <p>
        The Random Forest model has identified this transaction
        as potentially fraudulent.
        </p>

        <h2>
        Risk Score: {fraud_probability:.1f}%
        </h2>

        </div>
        """, unsafe_allow_html=True)

        st.error(
            "⚠️ This transaction requires additional verification."
        )

    else:

        st.markdown(f"""
        <div class="result-safe">

        <div class="result-title">
        ✅ LEGITIMATE TRANSACTION
        </div>

        <p>
        The Random Forest model has classified this transaction
        as legitimate.
        </p>

        <h2>
        Fraud Probability: {fraud_probability:.1f}%
        </h2>

        </div>
        """, unsafe_allow_html=True)

        st.success(
            "Transaction appears to be safe based on the model."
        )


    # ========================================================
    # RISK INDICATORS
    # ========================================================

    st.markdown("---")

    st.subheader("📊 Risk Indicators")

    r1, r2, r3, r4 = st.columns(4)


    with r1:

        if transaction_amount_input > 3000:
            st.warning("💰 High Amount")
        else:
            st.success("💰 Normal Amount")


    with r2:

        if international_value:
            st.warning("🌍 International")
        else:
            st.success("🏠 Domestic")


    with r3:

        if location_change_value:
            st.warning("📍 Location Changed")
        else:
            st.success("📍 Location Stable")


    with r4:

        if previous_fraud_value:
            st.warning("🚨 Previous Fraud")
        else:
            st.success("✅ No Fraud History")


# ============================================================
# FOOTER
# ============================================================

st.markdown("""
<div class="footer">

🛡️ Credit Card Fraud Detection System  
<br>
Machine Learning Project • Random Forest Classification

</div>
""", unsafe_allow_html=True)