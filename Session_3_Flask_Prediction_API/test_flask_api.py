from app import app


def run_tests():
    client = app.test_client()

    # 1. Health check
    health_resp = client.get("/health")
    health_data = health_resp.get_json()
    print("GET /health ->", health_resp.status_code, health_data)
    assert health_resp.status_code == 200
    assert health_data == {"status": "ok", "model_version": "v1"}

    # 2. Valid /predict with exact required input: 4, 32000, 150, 1, 2
    valid_payload = {
        "age_years": 4,
        "km_driven": 32000,
        "engine_cc": 150,
        "owner_count": 1,
        "brand_tier": 2,
    }
    valid_resp = client.post("/predict", json=valid_payload)
    valid_data = valid_resp.get_json()
    print("POST /predict (valid) ->", valid_resp.status_code, valid_data)
    assert valid_resp.status_code == 200
    assert "predicted_price_inr" in valid_data
    assert valid_data["model_version"] == "v1"

    # 3. Bad /predict cases (must all return 400)
    bad_cases = [
        ("missing_field", {"age_years": 4, "km_driven": 32000, "engine_cc": 150, "owner_count": 1}),
        ("non_numeric", {"age_years": 4, "km_driven": "thirty-two thousand", "engine_cc": 150, "owner_count": 1, "brand_tier": 2}),
        ("age_out_of_range", {"age_years": 35, "km_driven": 32000, "engine_cc": 150, "owner_count": 1, "brand_tier": 2}),
        ("negative_km_driven", {"age_years": 4, "km_driven": -500, "engine_cc": 150, "owner_count": 1, "brand_tier": 2}),
    ]

    for name, payload in bad_cases:
        resp = client.post("/predict", json=payload)
        print(f"POST /predict ({name}) ->", resp.status_code, resp.get_json())
        assert resp.status_code == 400

    non_json_resp = client.post("/predict", data="not valid json", content_type="text/plain")
    print("POST /predict (not_json) ->", non_json_resp.status_code, non_json_resp.get_json())
    assert non_json_resp.status_code == 400

    # 4. /predict_batch for 3 listings matches 3 separate /predict calls
    three_listings = [
        {"age_years": 1, "km_driven": 5500, "engine_cc": 125, "owner_count": 1, "brand_tier": 2},
        {"age_years": 3, "km_driven": 18000, "engine_cc": 350, "owner_count": 1, "brand_tier": 3},
        {"age_years": 8, "km_driven": 52000, "engine_cc": 110, "owner_count": 2, "brand_tier": 1},
    ]
    individual_prices = []
    for item in three_listings:
        r = client.post("/predict", json=item)
        assert r.status_code == 200
        individual_prices.append(r.get_json()["predicted_price_inr"])

    batch_resp = client.post("/predict_batch", json=three_listings)
    batch_data = batch_resp.get_json()
    print("POST /predict_batch (3 listings) ->", batch_resp.status_code, batch_data)
    assert batch_resp.status_code == 200
    assert batch_data["predicted_prices_inr"] == individual_prices

    # 5. /predict_batch error cases (empty list and >100 items)
    empty_resp = client.post("/predict_batch", json=[])
    print("POST /predict_batch (empty) ->", empty_resp.status_code, empty_resp.get_json())
    assert empty_resp.status_code == 400

    over_limit_resp = client.post("/predict_batch", json=[valid_payload] * 101)
    print("POST /predict_batch (101 items) ->", over_limit_resp.status_code, over_limit_resp.get_json())
    assert over_limit_resp.status_code == 400

    print("\nALL FLASK API TESTS PASSED!")


if __name__ == "__main__":
    run_tests()
