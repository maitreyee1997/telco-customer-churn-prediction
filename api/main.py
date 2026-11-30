"""
Telco Customer Churn Prediction API (FastAPI)

Run locally:
    uvicorn api.main:app --reload
Then open http://127.0.0.1:8000/docs
"""

import os
import warnings
from pathlib import Path
from typing import List, Literal, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# The saved XGBoost model was pickled with an older version; prediction still works.
warnings.filterwarnings("ignore", category=UserWarning, module="xgboost")

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", BASE_DIR / "models" / "churn_pipeline.pkl"))

# Business threshold: lower than 0.5 to catch more churners (higher recall)
THRESHOLD = 0.3
MAX_BATCH = 100

YesNo = Literal["Yes", "No"]
InternetDependent = Literal["Yes", "No", "No internet service"]


class Customer(BaseModel):
    gender: Literal["Male", "Female"]
    SeniorCitizen: Literal[0, 1]
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(..., ge=0, le=100, description="Months with the company")
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: InternetDependent
    OnlineBackup: InternetDependent
    DeviceProtection: InternetDependent
    TechSupport: InternetDependent
    StreamingTV: InternetDependent
    StreamingMovies: InternetDependent
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    MonthlyCharges: float = Field(..., gt=0, le=500)
    TotalCharges: Optional[float] = Field(
        None, ge=0, description="If empty, tenure x MonthlyCharges is used"
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "No",
                "Dependents": "No",
                "tenure": 2,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "Yes",
                "StreamingMovies": "Yes",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 95.5,
                "TotalCharges": 191.0,
            }
        }
    }


class Prediction(BaseModel):
    churn_probability: float
    prediction: Literal["Churn", "No Churn"]
    risk_level: Literal["Low", "Medium", "High"]
    threshold: float
    retention_tips: List[str]


class BatchRequest(BaseModel):
    customers: List[Customer] = Field(..., min_length=1, max_length=MAX_BATCH)


class BatchResponse(BaseModel):
    count: int
    predictions: List[Prediction]


def load_model():
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model file not found: {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


model = load_model()

app = FastAPI(
    title="Telco Customer Churn Prediction API",
    description=(
        "Predicts the probability that a telecom customer will churn, "
        "using an XGBoost pipeline (encoding + scaling + model). "
        f"Decision threshold = {THRESHOLD} (optimised for recall)."
    ),
    version="1.0.0",
)


def risk_level(prob: float) -> str:
    if prob < THRESHOLD:
        return "Low"
    if prob < 0.6:
        return "Medium"
    return "High"


def retention_tips(c: Customer, prob: float) -> List[str]:
    tips = []
    if c.Contract == "Month-to-month":
        tips.append("Offer an annual contract with a 15-20% discount.")
    if c.tenure < 12:
        tips.append("New customer: offer 3 months of free add-on services.")
    if c.MonthlyCharges > 70:
        tips.append("High monthly charges: offer a customised discount bundle.")
    if c.TechSupport == "No":
        tips.append("Offer a free 1-month tech support trial.")
    if c.OnlineSecurity == "No":
        tips.append("Add online security for free to increase perceived value.")
    if c.InternetService == "Fiber optic":
        tips.append("Premium fiber customer: provide priority support.")
    if prob >= 0.6:
        tips.append("Very high risk: escalate to the retention team for a direct call.")
    if not tips:
        tips.append("Customer looks satisfied: maintain regular check-ins.")
    return tips


def to_frame(customers: List[Customer]) -> pd.DataFrame:
    rows = []
    for c in customers:
        row = c.model_dump()
        if row["TotalCharges"] is None:
            row["TotalCharges"] = row["tenure"] * row["MonthlyCharges"]
        rows.append(row)
    return pd.DataFrame(rows)[list(model.feature_names_in_)]


def predict_many(customers: List[Customer]) -> List[Prediction]:
    try:
        probs = model.predict_proba(to_frame(customers))[:, 1]
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {error}")

    results = []
    for c, p in zip(customers, probs):
        p = float(p)
        results.append(
            Prediction(
                churn_probability=round(p, 4),
                prediction="Churn" if p >= THRESHOLD else "No Churn",
                risk_level=risk_level(p),
                threshold=THRESHOLD,
                retention_tips=retention_tips(c, p),
            )
        )
    return results


@app.get("/")
def root():
    return {
        "message": "Telco Customer Churn Prediction API",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None, "threshold": THRESHOLD}


@app.post("/predict", response_model=Prediction)
def predict(customer: Customer):
    return predict_many([customer])[0]


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(request: BatchRequest):
    predictions = predict_many(request.customers)
    return BatchResponse(count=len(predictions), predictions=predictions)
