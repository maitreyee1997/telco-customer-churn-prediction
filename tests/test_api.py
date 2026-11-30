from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)

HIGH_RISK = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
    "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
    "StreamingMovies": "Yes", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 95.5, "TotalCharges": 191.0,
}

LOW_RISK = {
    "gender": "Male", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "Yes",
    "tenure": 70, "PhoneService": "Yes", "MultipleLines": "Yes",
    "InternetService": "DSL", "OnlineSecurity": "Yes", "OnlineBackup": "Yes",
    "DeviceProtection": "Yes", "TechSupport": "Yes", "StreamingTV": "No",
    "StreamingMovies": "No", "Contract": "Two year", "PaperlessBilling": "No",
    "PaymentMethod": "Credit card (automatic)", "MonthlyCharges": 60.0,
}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["model_loaded"] is True


def test_predict_returns_valid_probability():
    r = client.post("/predict", json=HIGH_RISK)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["prediction"] in ("Churn", "No Churn")
    assert body["retention_tips"]


def test_high_risk_scores_above_low_risk():
    high = client.post("/predict", json=HIGH_RISK).json()["churn_probability"]
    low = client.post("/predict", json=LOW_RISK).json()["churn_probability"]
    assert high > low


def test_total_charges_optional():
    r = client.post("/predict", json=LOW_RISK)  # no TotalCharges
    assert r.status_code == 200


def test_invalid_category_rejected():
    bad = dict(HIGH_RISK, Contract="Weekly")
    assert client.post("/predict", json=bad).status_code == 422


def test_missing_field_rejected():
    bad = dict(HIGH_RISK)
    del bad["tenure"]
    assert client.post("/predict", json=bad).status_code == 422


def test_negative_tenure_rejected():
    bad = dict(HIGH_RISK, tenure=-5)
    assert client.post("/predict", json=bad).status_code == 422


def test_batch():
    r = client.post("/predict/batch", json={"customers": [HIGH_RISK, LOW_RISK]})
    assert r.status_code == 200
    assert r.json()["count"] == 2


def test_empty_batch_rejected():
    assert client.post("/predict/batch", json={"customers": []}).status_code == 422
