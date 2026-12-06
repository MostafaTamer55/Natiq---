import hmac
import os
import threading
import time

import requests
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

EXPECTED = {"letter": 42, "control": 84}
TOKEN_TTL = 20 * 3600


def _env(name):
    v = os.environ.get(name)
    if not v:
        raise RuntimeError(f"missing environment variable {name}")
    return v


CLIENT_KEY = _env("NATIQ_CLIENT_KEY")
INFER_URL = _env("MODELARTS_URL")
SKIP_IAM = os.environ.get("NATIQ_SKIP_IAM") == "1"   # local testing only

app = FastAPI()
_session = requests.Session()
_tok = {"value": None, "at": 0.0}
_lock = threading.Lock()


def _token():
    with _lock:
        if _tok["value"] and time.time() - _tok["at"] < TOKEN_TTL:
            return _tok["value"]
        body = {"auth": {
            "identity": {"methods": ["password"], "password": {"user": {
                "name": _env("HW_IAM_USER"),
                "password": _env("HW_IAM_PASSWORD"),
                "domain": {"name": _env("HW_IAM_DOMAIN")}}}},
            "scope": {"project": {"name": _env("HW_PROJECT_NAME")}}}}
        r = _session.post(f"https://iam.{_env('HW_REGION')}.myhuaweicloud.com/v3/auth/tokens",
                          json=body, timeout=10)
        r.raise_for_status()
        _tok.update(value=r.headers["X-Subject-Token"], at=time.time())
        return _tok["value"]


class Req(BaseModel):
    type: str = "letter"
    features: list[float]


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/predict")
def predict(r: Req, x_natiq_key: str | None = Header(default=None)):
    if not x_natiq_key or not hmac.compare_digest(x_natiq_key.encode(), CLIENT_KEY.encode()):
        raise HTTPException(401, "bad key")
    n = EXPECTED.get(r.type)
    if n is None:
        raise HTTPException(400, f"unknown type {r.type!r}")
    if len(r.features) != n:
        raise HTTPException(400, f"expected {n} features, got {len(r.features)}")

    t0 = time.time()
    try:
        headers = {} if SKIP_IAM else {"X-Auth-Token": _token()}
        res = _session.post(INFER_URL, json={"type": r.type, "features": r.features},
                            headers=headers, timeout=5)
    except requests.RequestException:
        raise HTTPException(502, "model service or auth unreachable")
    if res.status_code == 401:
        _tok["value"] = None            # token expired or rejected: fetch a new one next time
    if res.status_code != 200:
        raise HTTPException(502, f"model service returned {res.status_code}")
    out = res.json()
    if "label" not in out or "confidence" not in out:
        raise HTTPException(502, "unexpected response from model service")
    out["server_ms"] = round((time.time() - t0) * 1000, 1)
    return out
