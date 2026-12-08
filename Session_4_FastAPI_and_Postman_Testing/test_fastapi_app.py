from fastapi.testclient import TestClient
from app import app as flask_app
from fastapi_app import app as fastapi_app


def run_tests():
    client = TestClient(fastapi_app)
    flask_client = flask_app.test_client()

    # 1. GET /health
    r_health = client.get("/health")
    print("GET /health ->", r_health.status_code, r_health.json())
    assert r_health.status_code == 200
    assert r_health.json() == {"status": "ok", "model_version": "v1"}

    # 2. POST /predict valid input 1 (must match Flask API price)
    payload_1 = {
        "age_years": 4,
        "km_driven": 32000,
        "engine_cc": 150,
        "owner_count": 1,
        "brand_tier": 2,
    }
    r_pred1 = client.post("/predict", json=payload_1)
    flask_pred1 = flask_client.post("/predict", json=payload_1).get_json()["predicted_price_inr"]
    print("POST /predict (valid 1) ->", r_pred1.status_code, r_pred1.json(), "| Flask:", flask_pred1)
    assert r_pred1.status_code == 200
    assert r_pred1.json()["predicted_price_inr"] > 0
    assert r_pred1.json()["predicted_price_inr"] == flask_pred1

    # 3. POST /predict valid input 2
    payload_2 = {
        "age_years": 2,
        "km_driven": 12000,
        "engine_cc": 200,
        "owner_count": 1,
        "brand_tier": 3,
    }
    r_pred2 = client.post("/predict", json=payload_2)
    print("POST /predict (valid 2) ->", r_pred2.status_code, r_pred2.json())
    assert r_pred2.status_code == 200
    assert r_pred2.json()["predicted_price_inr"] > 0

    # 4. error_cases
    r_404 = client.post("/predicts", json=payload_1)
    print("POST /predicts (404) ->", r_404.status_code, r_404.json())
    assert r_404.status_code == 404

    r_405 = client.get("/predict")
    print("GET /predict (405) ->", r_405.status_code, r_405.json())
    assert r_405.status_code == 405

    r_missing = client.post("/predict", json={"age_years": 4, "km_driven": 32000, "owner_count": 1, "brand_tier": 2})
    print("POST /predict (missing engine_cc, 422) ->", r_missing.status_code, r_missing.json())
    assert r_missing.status_code == 422
    assert r_missing.json() == {"error": "invalid_input", "fields": ["engine_cc"]}

    r_bad_type = client.post("/predict", json={"age_years": 4, "km_driven": "abc", "engine_cc": 150, "owner_count": 1, "brand_tier": 2})
    print("POST /predict (km_driven='abc', 422) ->", r_bad_type.status_code, r_bad_type.json())
    assert r_bad_type.status_code == 422
    assert r_bad_type.json() == {"error": "invalid_input", "fields": ["km_driven"]}

    print("\nALL FASTAPI & POSTMAN-CASE TESTS PASSED!")


if __name__ == "__main__":
    run_tests()
