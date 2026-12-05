"""Validate one application, score it and explain the model output."""
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
import shap
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field
from xgboost import XGBClassifier

from risk import FEATURE_LABELS, HIGH_CUTOFF, LOW_CUTOFF, make_features, risk_band

MODEL_PATH = Path(__file__).resolve().parent / "artifacts" / "kaggle_model.json"


class Application(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    annual_income: float = Field(ge=4_000, le=6_000_000)
    loan_amount: float = Field(ge=500, le=35_000)
    employment_years: float | None = Field(default=None, ge=0, le=70)
    credit_history_years: int = Field(ge=2, le=30)
    prior_default: bool


@asynccontextmanager
async def lifespan(app):
    if not MODEL_PATH.is_file():
        raise RuntimeError("Run python train.py to create artifacts/kaggle_model.json.")
    model = XGBClassifier(n_jobs=2)
    model.load_model(MODEL_PATH)
    app.state.model = model
    app.state.explainer = shap.TreeExplainer(model, model_output="raw")
    yield


app = FastAPI(title="Explainable Credit Risk", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ready"}


@app.post("/predict")
def predict(application: Application, request: Request):
    features = make_features(pd.DataFrame([application.model_dump()]))
    probability = float(request.app.state.model.predict_proba(features)[0, 1])
    explanation = request.app.state.explainer(features)[0]
    row = features.iloc[0]
    factors = [
        {
            "feature": FEATURE_LABELS[name],
            "value": None if pd.isna(row[name]) else float(row[name]),
            "shap_log_odds": float(contribution),
        }
        for name, contribution in zip(features.columns, explanation.values)
    ]
    factors.sort(key=lambda factor: abs(factor["shap_log_odds"]), reverse=True)
    return {
        "default_probability": probability,
        "risk_band": risk_band(probability),
        "cutoffs": {"review": LOW_CUTOFF, "high": HIGH_CUTOFF},
        "base_log_odds": float(explanation.base_values),
        "factors": factors,
    }
