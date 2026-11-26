import os
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="Customer Churn Prediction API", version="1.0.0")

MODEL_PATH = 'models/best_churn_model.pkl'
model = None

@app.on_event("startup")
def load_model():
    global model
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
        print("Model loaded successfully.")
    else:
        print("Model file not found!")

class CustomerData(BaseModel):
    gender: str = "Female"
    SeniorCitizen: int = 0
    Partner: str = "Yes"
    Dependents: str = "No"
    tenure: int = 12
    PhoneService: str = "Yes"
    MultipleLines: str = "No"
    InternetService: str = "Fiber optic"
    OnlineSecurity: str = "No"
    OnlineBackup: str = "Yes"
    DeviceProtection: str = "No"
    TechSupport: str = "No"
    StreamingTV: str = "Yes"
    StreamingMovies: str = "Yes"
    Contract: str = "Month-to-month"
    PaperlessBilling: str = "Yes"
    PaymentMethod: str = "Electronic check"
    MonthlyCharges: float = 70.35
    TotalCharges: float = 844.2

@app.get("/")
def home():
    return {"message": "API is running. Go to /docs for Swagger UI."}

@app.post("/predict")
def predict_churn(data: CustomerData):
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded.")
    try:
        df_input = pd.DataFrame([data.dict()])
        
        # Feature Engineering inside API
        df_input['TenureGroup'] = pd.cut(
            df_input['tenure'], bins=[-1, 12, 24, 48, 72], labels=['0-1 yr', '1-2 yrs', '2-4 yrs', '4+ yrs']
        )
        df_input['AvgMonthlySpend'] = df_input['TotalCharges'] / (df_input['tenure'] + 1)
        
        service_cols = ['PhoneService', 'MultipleLines', 'InternetService', 
                        'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 
                        'TechSupport', 'StreamingTV', 'StreamingMovies']
        df_input['TotalServices'] = df_input[service_cols].apply(
            lambda row: sum(1 for val in row if str(val).lower() not in ['no', 'no internet service', 'no phone service']), 
            axis=1
        )
        
        probability = float(model.predict_proba(df_input)[0][1])
        prediction = int(model.predict(df_input)[0])
        
        return {
            "churn_probability": round(probability, 4),
            "churn_prediction": prediction,
            "risk_status": "High Risk" if probability > 0.5 else "Low Risk"
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))