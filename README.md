# 📉 Telco Customer Churn Prediction (Production-Ready ML Pipeline)

An end-to-end Machine Learning project designed to predict telecom customer churn using a business-focused modeling approach.

This project follows a modular production-style architecture and includes threshold optimization to maximize business impact.

---

# 🚀 REST API (FastAPI + Docker)

The trained XGBoost pipeline is also served as a REST API.

**Live API docs:** https://churn-api-thkp.onrender.com/docs

_(Free tier: the first request after a while can take about 50 seconds while the service wakes up.)_

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Service and model status |
| POST | `/predict` | Churn probability, label, risk level and retention tips for one customer |
| POST | `/predict/batch` | Same for up to 100 customers |

Input is validated with Pydantic (allowed categories, value ranges, required fields); invalid requests return HTTP 422.
Decision threshold is **0.3** to favour recall (catching more churners).

**Example request**
```bash
curl -X POST https://churn-api-thkp.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d '{"gender":"Female","SeniorCitizen":0,"Partner":"No","Dependents":"No","tenure":2,"PhoneService":"Yes","MultipleLines":"No","InternetService":"Fiber optic","OnlineSecurity":"No","OnlineBackup":"No","DeviceProtection":"No","TechSupport":"No","StreamingTV":"Yes","StreamingMovies":"Yes","Contract":"Month-to-month","PaperlessBilling":"Yes","PaymentMethod":"Electronic check","MonthlyCharges":95.5}'
```

**Example response**
```json
{
  "churn_probability": 0.9219,
  "prediction": "Churn",
  "risk_level": "High",
  "threshold": 0.3,
  "retention_tips": ["Offer an annual contract with a 15-20% discount.", "..."]
}
```

**Run locally**
```bash
pip install -r requirements-api.txt
uvicorn api.main:app --reload
# open http://127.0.0.1:8000/docs
```

**Run with Docker**
```bash
docker build -t churn-api .
docker run -p 8000:8000 churn-api
# open http://localhost:8000/docs
```

**Tests**
```bash
pip install pytest httpx
python -m pytest tests
```
9 tests cover health check, valid predictions, risk ordering, optional fields, invalid categories, missing fields, negative values and batch limits.

**Deployment:** Docker image deployed on Render (free tier). The free instance sleeps after 15 minutes of inactivity, so the first request can take about a minute.

---

# 🧠 Business Context

Customer churn directly impacts company revenue.

In churn prediction:

* False Negative → Customer leaves unnoticed → Revenue Loss ❌
* False Positive → Extra retention effort → Acceptable operational cost ✅

Therefore, this project prioritizes **Recall over Accuracy** to improve customer retention effectiveness.

---

# 🎯 Project Objective

* Identify high-risk customers
* Reduce missed churn cases
* Support data-driven retention strategies
* Deploy a production-ready ML pipeline

---

# 📂 Dataset Information

* Source: Kaggle – Telco Customer Churn Dataset
* Records: 7,000+ customers
* Target Variable: `Churn (Yes / No)`

### Features Include:

* Demographics
* Account information
* Services subscribed
* Contract details
* Payment method
* Monthly & Total charges

---

# 🏗 Project Architecture

```text id="jyn0hv"
telco-customer-churn/
│
├── data/
├── models/
│   └── churn_pipeline.pkl
├── src/
│   ├── train.py
│   ├── predict.py
│   └── utils.py
├── api/
│   └── main.py          # FastAPI service
├── tests/
│   └── test_api.py      # API tests
├── application.py       # Streamlit app
├── Dockerfile
├── requirements.txt
├── requirements-api.txt
└── README.md
```

✔ Modular code structure
✔ Separated training & inference logic
✔ Production-ready workflow

---

# 🔄 Machine Learning Workflow

1. Data Cleaning
2. Feature Engineering
3. One-Hot Encoding
4. Feature Scaling
5. Train-Test Split
6. XGBoost Training
7. Cross Validation
8. Threshold Optimization
9. Evaluation & Model Saving

---

# 🤖 Model Selection

## Final Model: XGBoost Classifier

### Why XGBoost?

* Handles non-linear relationships effectively
* Strong performance on tabular datasets
* Works well with mixed feature types
* Robust and scalable for production use

---

# 📊 Model Evaluation

## 🔹 Default Threshold (0.5)

| Metric          | Performance |
| --------------- | ----------- |
| Accuracy        | ~77%        |
| Recall          | Lower       |
| False Negatives | Higher      |

❌ Problem: Many actual churn customers were missed.

---

## 🔹 Optimized Threshold (0.3)

| Metric          | Performance            |
| --------------- | ---------------------- |
| Accuracy        | ~73%                   |
| Recall          | Significantly Improved |
| False Negatives | Reduced                |

✔ Improved churn detection
✔ Better customer retention targeting
✔ Stronger business decision support

---

# 📈 Cross Validation

* Applied 5-Fold Cross Validation
* Stable Recall performance across folds
* ROC-AUC evaluation performed

This helps ensure the model generalizes well and avoids overfitting.

---

# 📊 Confusion Matrix Analysis

## At Threshold = 0.5

* More False Negatives
* Lower churn detection rate

## At Threshold = 0.3

* Reduced False Negatives
* Improved Recall
* Slight Precision drop (acceptable business tradeoff)

---

# 🎯 Why Threshold Optimization Matters

In real-world business scenarios:

* Missing a churn customer = Revenue Loss
* Incorrectly flagging a safe customer = Retention campaign cost

Therefore, optimizing Recall improves overall business impact.

---

# 📌 Key Business Insight

Instead of maximizing only accuracy, this project focuses on reducing False Negatives because missing actual churn customers causes direct revenue loss.

By lowering the prediction threshold from `0.5 → 0.3`:

* More high-risk customers are identified
* Recall improves significantly
* Retention campaigns become more effective
* Business impact improves despite a small drop in precision

---

# 💾 Model Saving

Entire preprocessing + model pipeline saved using:

```python id="90sxb7"
joblib.dump(pipeline, "models/churn_pipeline.pkl")
```

The saved pipeline includes:

* Encoding
* Scaling
* Model
* Threshold logic

---

# 🌐 Live Dashboard

Interactive AI-assisted HTML dashboard:

👉 [Live Demo](https://claude.ai/public/artifacts/d0fd4ac8-c861-40f0-9d46-da590a3e1390)

The dashboard visualizes:

* Churn trends
* Feature importance
* Threshold comparison
* Customer risk prediction
* Business impact analysis

---

# 🚀 Deployment (Streamlit Application)

The project includes a fully interactive Streamlit application.

## Run Locally

```bash id="g2gq6w"
git clone <your-repo-link>
cd telco-customer-churn

pip install -r requirements.txt

streamlit run app.py
```

---

# 🧠 Key ML Concepts Applied

* Threshold Optimization
* Recall Optimization
* Cross Validation
* XGBoost Modeling
* Feature Engineering
* One-Hot Encoding
* Pipeline Serialization
* Business-Focused Evaluation
* Production-Style ML Workflow

---

# 🔮 Future Improvements

* SHAP Explainability
* Hyperparameter Tuning
* Docker Deployment
* Cloud Deployment (AWS/GCP)
* Real-time Prediction API
* Automated Retraining Pipeline

---

# 👩‍💻 Author

**Maitreyee**
Data Analyst | SQL | Power BI | Machine Learning | Customer Analytics

---

# ⭐ If You Found This Project Useful

Please consider giving this repository a ⭐ on GitHub!
