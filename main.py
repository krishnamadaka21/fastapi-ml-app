import pickle
from fastapi import FastAPI
import pandas as pd
from pydantic import BaseModel
import numpy as np

pipe = pickle.load(open(r"C:\Users\madak\Desktop\python_libraries\scikitlearn\learning_with_datasets\classification_based\medium\bank_marketing\bank_pipeline.pkl", "rb"))

class InputData(BaseModel):
    age: int
    job: str
    marital: str
    education: str
    default: str
    balance: int
    housing: str
    loan: str
    contact: str
    day: int
    month: str
    duration: int
    campaign: int
    pdays: int
    previous: int
    poutcome: str

app = FastAPI()

@app.get("/")
def home():
    return {"message": "Bank Marketing prediction API is running!"}

@app.post("/predict")
def predict(data: InputData):
    df = pd.DataFrame([data.dict()])  # FIXED HERE
    pred = pipe.predict(df)[0]
    return {"prediction": int(pred)}


sample = {
    'age': 45,
    'job': 'admin.',
    'marital': 'married',
    'education': 'secondary',
    'default': 'no',
    'balance': 1200,
    'housing': 'yes',
    'loan': 'no',
    'contact': 'cellular',
    'day': 15,
    'month': 'aug',
    'duration': 300,
    'campaign': 1,
    'pdays': 999,
    'previous': 0,
    'poutcome': 'unknown'
}

sample_df = pd.DataFrame([sample])
print(sample_df)
print(pipe.predict(sample_df))


# uvicorn learning_with_datasets.classification_based.medium.bank_marketing.main:app --reload --port 9020