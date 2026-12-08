import os
import requests
import streamlit as st
from scoring import score_application

st.set_page_config(page_title="Loan Risk Scorer", page_icon="🏦")
st.title("Narmada FinServe NBFC — Loan Risk Scorer")
st.write("Enter loan application details to evaluate default risk and lending decision.")

api_url = os.environ.get("API_URL")

with st.form("loan_application_form"):
    monthly_income_inr = st.number_input("Monthly Income (INR)", min_value=15000, max_value=150000, value=120000, step=1000)
    loan_amount_inr = st.number_input("Loan Amount (INR)", min_value=50000, max_value=500000, value=200000, step=5000)
    tenure_months = st.selectbox("Tenure (months)", options=[12, 24, 36, 48, 60], index=2)
    credit_score = st.number_input("Credit Score", min_value=300, max_value=900, value=780, step=5)
    existing_emi_inr = st.number_input("Existing EMI (INR)", min_value=0, max_value=30000, value=5000, step=500)
    submitted = st.form_submit_button("Score Application", type="primary")

if submitted:
    payload = {
        "monthly_income_inr": int(monthly_income_inr),
        "loan_amount_inr": int(loan_amount_inr),
        "tenure_months": int(tenure_months),
        "credit_score": int(credit_score),
        "existing_emi_inr": int(existing_emi_inr),
    }

    if api_url:
        response = requests.post(f"{api_url.rstrip('/')}/score", json=payload, timeout=10)
        response.raise_for_status()
        result = response.json()
        st.caption(f"Scored via FastAPI endpoint: `{api_url}`")
    else:
        result = score_application(payload)
        st.caption("Scored directly via `scoring.score_application`")

    prob = result["default_probability"]
    decision = result["decision"]

    st.metric(label="Default Probability", value=f"{prob:.3f}")
    if decision == "Approve":
        st.success(f"Decision: {decision}")
    elif decision == "Review":
        st.warning(f"Decision: {decision}")
    else:
        st.error(f"Decision: {decision}")
