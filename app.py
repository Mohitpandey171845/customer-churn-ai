from fastapi import FastAPI, HTTPException
from pathlib import Path
import joblib
import pandas as pd
from pydantic import BaseModel, Field

app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predict whether a telecom customer may leave.",
    version="1.0"
)

MODEL_PATH = Path(__file__).parent / "churn_model.pkl"
model = joblib.load(MODEL_PATH)


class CustomerData(BaseModel):
    gender: str = Field(pattern="^(Male|Female)$")
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: str = Field(pattern="^(Yes|No)$")
    Dependents: str
    tenure: int = Field(ge=0, le=72)
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)


@app.get("/")
def home():
    return {
        "message": "Customer Churn Prediction API is running!"
    }


@app.post("/predict")
def predict_churn(customer: CustomerData):
    try:
        customer_df = pd.DataFrame([customer.model_dump()])

        prediction = int(model.predict(customer_df)[0])
        probability = float(model.predict_proba(customer_df)[0][1])

        return {
            "prediction": "Yes" if prediction == 1 else "No",
            "churn_probability": round(probability * 100, 2),
            "message": (
                "Customer may leave"
                if prediction == 1
                else "Customer likely to stay"
            )
        }

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Prediction failed. Please check the input and model configuration."
        )