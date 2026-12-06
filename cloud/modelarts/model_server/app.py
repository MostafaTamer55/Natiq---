import os
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

MODEL_DIR = Path(os.environ.get("MODEL_DIR", "/home/ma-user/models"))

# type -> (model, expected number of features)
MODELS = {
    "letter": (joblib.load(MODEL_DIR / "sign_model.pkl"), 42),
    "control": (joblib.load(MODEL_DIR / "control_model.pkl"), 84),
}
for _name, (_m, _n) in MODELS.items():
    if _m.n_features_in_ != _n:
        raise RuntimeError(f"{_name} model expects {_m.n_features_in_} features, server expects {_n}")

app = FastAPI()


class Req(BaseModel):
    type: str = "letter"
    features: list[float]


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/")
def predict(r: Req):
    if r.type not in MODELS:
        raise HTTPException(400, f"unknown type {r.type!r}")
    model, n = MODELS[r.type]
    if len(r.features) != n:
        raise HTTPException(400, f"expected {n} features, got {len(r.features)}")
    x = np.asarray(r.features, dtype=float)
    if not np.isfinite(x).all():
        raise HTTPException(400, "features contain NaN or inf")
    p = model.predict_proba(x[None])[0]
    i = int(p.argmax())
    return {"label": str(model.classes_[i]), "confidence": float(p[i])}
