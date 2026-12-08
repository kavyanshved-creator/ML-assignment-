import os
import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

MODEL_VERSION = "v1"
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "bike_price_v1.joblib")
FEATURE_COLS = ["age_years", "km_driven", "engine_cc", "owner_count", "brand_tier"]

model = joblib.load(MODEL_PATH)

app = FastAPI(title="Bike Price API", version=MODEL_VERSION)


class BikeListing(BaseModel):
    age_years: int = Field(ge=0, le=30)
    km_driven: int = Field(ge=0)
    engine_cc: int = Field(ge=70, le=500)
    owner_count: int = Field(ge=1, le=5)
    brand_tier: int = Field(ge=1, le=3)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Return a clean 422 payload listing invalid or missing field names."""
    fields = list(dict.fromkeys(str(err["loc"][-1]) for err in exc.errors()))
    return JSONResponse(
        status_code=422,
        content={"error": "invalid_input", "fields": fields},
    )


@app.get("/health")
def health():
    """Health check endpoint."""
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.post("/predict")
def predict(listing: BikeListing):
    """Predict used two-wheeler resale price in INR."""
    row_df = pd.DataFrame([listing.model_dump()], columns=FEATURE_COLS)
    predicted_price = int(round(float(model.predict(row_df)[0])))
    return {
        "predicted_price_inr": predicted_price,
        "model_version": MODEL_VERSION,
    }
