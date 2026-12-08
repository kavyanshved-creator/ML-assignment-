import os
import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "bike_price_v1.joblib")
FEATURE_COLS = ["age_years", "km_driven", "engine_cc", "owner_count", "brand_tier"]


@st.cache_resource
def load_model():
    """Load the trained bike price model once and cache it across reruns."""
    return joblib.load(MODEL_PATH)


st.set_page_config(page_title="Used Two-Wheeler Price Predictor", page_icon="🏍️")
st.title("Used Two-Wheeler Price Predictor")
st.write("Estimate the resale price (INR) for a used two-wheeler listing.")

model = load_model()

age_years = st.number_input("Age (years)", min_value=0, max_value=30, value=4, step=1)
km_driven = st.number_input("Kilometers Driven", min_value=0, max_value=500000, value=32000, step=500)
engine_cc = st.selectbox("Engine CC", options=[100, 110, 125, 150, 160, 200, 350], index=3)
owner_count = st.number_input("Owner Count", min_value=1, max_value=5, value=1, step=1)
brand_tier = st.number_input("Brand Tier (1 = Economy, 2 = Mid, 3 = Premium)", min_value=1, max_value=3, value=2, step=1)

if st.button("Predict", type="primary"):
    input_df = pd.DataFrame(
        [{
            "age_years": int(age_years),
            "km_driven": int(km_driven),
            "engine_cc": int(engine_cc),
            "owner_count": int(owner_count),
            "brand_tier": int(brand_tier),
        }],
        columns=FEATURE_COLS,
    )
    predicted_price = int(round(float(model.predict(input_df)[0])))
    st.metric(label="Estimated Resale Price", value=f"₹{predicted_price:,}")
