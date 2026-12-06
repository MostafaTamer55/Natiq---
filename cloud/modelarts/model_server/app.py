import os
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_DIR = Path(os.getenv("MODEL_DIR", "/home/ma-user/models"))

sign_model = joblib.load(MODEL_DIR / "sign_model.pkl")
control_model = joblib.load(MODEL_DIR / "control_model.pkl")

app = FastAPI(title="Natiq ModelArts Inference API")


class PredictionRequest(BaseModel):
    type: Literal["letter", "control"] = "letter"
    features: list[float] = Field(min_length=1)


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/")
def predict(request: PredictionRequest):
    if request.type == "letter":
        model = sign_model
        expected_features = 42
    else:
        model = control_model
        expected_features = 84

    if len(request.features) != expected_features:
        raise HTTPException(
            status_code=400,
            detail=f"Expected {expected_features} features, got {len(request.features)}"
        )

    features = np.asarray(request.features, dtype=np.float64)

    if not np.isfinite(features).all():
        raise HTTPException(
            status_code=400,
            detail="Features must contain only finite numbers"
        )

    probabilities = model.predict_proba(features.reshape(1, -1))[0]

    index = int(np.argmax(probabilities))

    return {
        "label": str(model.classes_[index]),
        "confidence": float(probabilities[index])
    }
