import os
import joblib
import pandas as pd

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "loan_model.joblib")
FEATURE_COLS = [
    "monthly_income_inr",
    "loan_amount_inr",
    "tenure_months",
    "credit_score",
    "existing_emi_inr",
]

model = joblib.load(MODEL_PATH)


def score_application(data: dict) -> dict:
    """Score a loan application dictionary and return default probability and decision."""
    row_df = pd.DataFrame([data], columns=FEATURE_COLS)
    prob = round(float(model.predict_proba(row_df)[0, 1]), 3)

    if prob < 0.30:
        decision = "Approve"
    elif prob < 0.60:
        decision = "Review"
    else:
        decision = "Reject"

    return {
        "default_probability": prob,
        "decision": decision,
    }
