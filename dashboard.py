"""Streamlit interface for the credit risk API."""
import os

import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="Explainable Credit Risk")
st.title("Explainable Credit Risk")
st.caption("Student demo trained on Kaggle’s simulated credit bureau dataset. Use fictional applications.")

with st.form("application"):
    left, right = st.columns(2)
    with left:
        income = st.number_input("Annual income", 4_000, 6_000_000, 60_000, step=1_000)
        loan = st.number_input("Loan amount", 500, 35_000, 15_000, step=500)
        employment = st.number_input("Years employed (leave blank if unknown)", 0, 70, value=None)
    with right:
        history = st.number_input("Years of credit history", 2, 30, 6)
        prior_default = st.checkbox("Prior default on file")
    submitted = st.form_submit_button("Estimate risk", type="primary")

if submitted:
    application = {
        "annual_income": income,
        "loan_amount": loan,
        "employment_years": employment,
        "credit_history_years": history,
        "prior_default": prior_default,
    }
    api_url = os.environ.get("API_URL", "http://127.0.0.1:8000").rstrip("/")
    try:
        response = requests.post(f"{api_url}/predict", json=application, timeout=10)
        response.raise_for_status()
    except requests.RequestException:
        st.error("The prediction request failed. Check that the FastAPI server is running.")
        st.stop()

    result = response.json()
    left, right = st.columns(2)
    left.metric("Estimated default probability", f"{result['default_probability']:.1%}")
    right.metric("Risk band", result["risk_band"])
    cutoffs = result["cutoffs"]
    st.caption(f"Review at {cutoffs['review']:.1%} · High risk at {cutoffs['high']:.1%}")

    st.subheader("What moved this prediction?")
    st.caption("Positive SHAP values raise the model's risk score. Negative values lower it.")
    factors = pd.DataFrame(result["factors"]).rename(columns={
        "feature": "Feature", "value": "Input value", "shap_log_odds": "SHAP (log-odds)",
    })
    st.bar_chart(factors, x="Feature", y="SHAP (log-odds)", horizontal=True)
    st.dataframe(factors.round(3), hide_index=True)
