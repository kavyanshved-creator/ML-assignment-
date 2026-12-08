import math
import os
import joblib
import pandas as pd
from flask import Flask, jsonify, request

MODEL_VERSION = "v1"
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "bike_price_v1.joblib")
FEATURE_COLS = ["age_years", "km_driven", "engine_cc", "owner_count", "brand_tier"]

model = joblib.load(MODEL_PATH)

app = Flask(__name__)


def validate_listing(record) -> tuple[bool, str]:
    """Validate a single two-wheeler listing payload."""
    if not isinstance(record, dict):
        return False, "Listing must be a JSON object."

    missing = [col for col in FEATURE_COLS if col not in record]
    if missing:
        return False, f"Missing required field(s): {', '.join(missing)}"

    for field in FEATURE_COLS:
        val = record[field]
        if val is None or isinstance(val, bool) or not isinstance(val, (int, float)):
            return False, f"Field '{field}' must be a number."
        if not math.isfinite(float(val)):
            return False, f"Field '{field}' must be finite."

    if not (0 <= float(record["age_years"]) <= 30):
        return False, "Field 'age_years' must be between 0 and 30."

    if float(record["km_driven"]) < 0:
        return False, "Field 'km_driven' must not be negative."

    return True, ""


@app.get("/health")
def health():
    """Health check endpoint reporting service status and loaded model version."""
    return jsonify({"status": "ok", "model_version": MODEL_VERSION}), 200


@app.post("/predict")
def predict():
    """Predict resale price (INR) for a single two-wheeler listing."""
    payload = request.get_json(silent=True)
    if payload is None:
        return jsonify({"error": "Request body must be valid JSON."}), 400

    is_valid, message = validate_listing(payload)
    if not is_valid:
        return jsonify({"error": message}), 400

    row_df = pd.DataFrame([payload], columns=FEATURE_COLS)
    predicted_price = int(round(float(model.predict(row_df)[0])))
    return jsonify({
        "predicted_price_inr": predicted_price,
        "model_version": MODEL_VERSION,
    }), 200


@app.post("/predict_batch")
def predict_batch():
    """Predict resale prices (INR) for a batch of up to 100 listings."""
    payload = request.get_json(silent=True)
    if payload is None or not isinstance(payload, list):
        return jsonify({"error": "Request body must be a JSON list."}), 400

    if len(payload) == 0:
        return jsonify({"error": "Batch list must not be empty."}), 400

    if len(payload) > 100:
        return jsonify({"error": "Batch list must contain at most 100 listings."}), 400

    for idx, item in enumerate(payload):
        is_valid, message = validate_listing(item)
        if not is_valid:
            return jsonify({"error": f"Item at index {idx}: {message}"}), 400

    batch_df = pd.DataFrame(payload, columns=FEATURE_COLS)
    predictions = [int(round(float(p))) for p in model.predict(batch_df)]
    return jsonify({
        "predicted_prices_inr": predictions,
        "model_version": MODEL_VERSION,
    }), 200


if __name__ == "__main__":
    app.run(port=5000)
