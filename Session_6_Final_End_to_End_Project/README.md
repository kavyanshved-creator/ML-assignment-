# Narmada FinServe NBFC — Loan Risk App

End-to-end loan default risk prediction system trained on synthetic NBFC data, served via FastAPI (`api.py`) and an interactive Streamlit UI (`app.py`).

## Live URL
<!-- Replace with your deployed Streamlit Community Cloud URL -->
Pending deployment on Streamlit Community Cloud (`https://<your-app>.streamlit.app`)

## Test Applications & Results

| Monthly Income (INR) | Loan Amount (INR) | Tenure (Months) | Credit Score | Existing EMI (INR) | Default Probability | Decision |
|---:|---:|---:|---:|---:|---:|---|
| 120,000 | 200,000 | 36 | 780 | 5,000 | 0.024 | Approve |
| 22,000 | 400,000 | 12 | 450 | 9,000 | 0.940 | Reject |
| 55,000 | 300,000 | 36 | 630 | 8,000 | 0.394 | Review |

## Project Steps (Training to Deployment)
1. **Model Training (`loan_risk_training.ipynb`)**: Generated 4,000 loan applications for Narmada FinServe NBFC (`np.random.default_rng(42)`), trained `RandomForestClassifier(n_estimators=100, max_depth=6, class_weight="balanced", random_state=42)` on a stratified 80/20 split, evaluated with `classification_report`, and saved `loan_model.joblib`.
2. **Scoring Module (`scoring.py`)**: Loads `loan_model.joblib` once and exposes `score_application(data)` returning `default_probability` (3 decimals) and `decision` (`Approve` < 0.30, `Review` 0.30–0.599, `Reject` >= 0.60).
3. **REST API (`api.py`)**: FastAPI app with Pydantic validation exposing `POST /score` (run locally with `uvicorn api:app --port 8000`).
4. **Web UI (`app.py`)**: Streamlit form that calls `POST /score` when `API_URL` is set, or falls back to `score_application` directly when `API_URL` is unset (used for Streamlit Community Cloud).
5. **Cloud Deployment (`requirements.txt`)**: Minimal Streamlit Cloud dependency list (`streamlit`, `joblib`, `pandas`, `numpy`, `requests`, `scikit-learn==1.9.1`) without `fastapi` or `uvicorn`.
