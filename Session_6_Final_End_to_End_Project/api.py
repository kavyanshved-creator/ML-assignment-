from fastapi import FastAPI
from pydantic import BaseModel, Field
from scoring import score_application

app = FastAPI(title="Loan Risk Scoring API")


class LoanApplication(BaseModel):
    monthly_income_inr: float = Field(gt=0)
    loan_amount_inr: float = Field(gt=0)
    tenure_months: int = Field(ge=12, le=60)
    credit_score: int = Field(ge=300, le=900)
    existing_emi_inr: float = Field(ge=0)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/score")
def score(application: LoanApplication):
    """Validate loan application inputs and return default probability and decision."""
    return score_application(application.model_dump())
