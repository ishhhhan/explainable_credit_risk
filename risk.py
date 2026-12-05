"""Shared feature preparation and illustrative decision costs."""
import pandas as pd

APPROVE_DEFAULT_COST = 10
REVIEW_COST = 1
DECLINE_NONDEFAULT_COST = 1.5

LOW_CUTOFF = REVIEW_COST / APPROVE_DEFAULT_COST
HIGH_CUTOFF = (DECLINE_NONDEFAULT_COST - REVIEW_COST) / DECLINE_NONDEFAULT_COST

FEATURE_LABELS = {
    "loan_to_income": "Loan-to-income ratio",
    "employment_years": "Years employed",
    "credit_history_years": "Years of credit history",
    "prior_default": "Prior default on file",
}


def make_features(applications):
    return pd.DataFrame({
        "loan_to_income": applications["loan_amount"] / applications["annual_income"],
        "employment_years": pd.to_numeric(applications["employment_years"]),
        "credit_history_years": applications["credit_history_years"],
        "prior_default": applications["prior_default"].astype(int),
    })


def risk_band(probability):
    if probability < LOW_CUTOFF:
        return "Low"
    if probability < HIGH_CUTOFF:
        return "Medium"
    return "High"
