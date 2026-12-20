
from pathlib import Path
import time
import joblib

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response
from pydantic import BaseModel

from prometheus_client import (
    Counter,
    Histogram,
    Gauge,
    generate_latest,
    CONTENT_TYPE_LATEST
)

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "internalign_model.joblib"

app = FastAPI(
    title="InternAlign AI Model API",
    description="Internship suitability prediction API with Prometheus monitoring",
    version="1.1.0"
)

model = None

# Prometheus metrics
REQUEST_COUNT = Counter(
    "internalign_http_requests_total",
    "Total HTTP requests",
    ["method", "endpoint", "status"]
)

REQUEST_LATENCY = Histogram(
    "internalign_http_request_duration_seconds",
    "HTTP request processing time",
    ["method", "endpoint"]
)

MODEL_LOADED = Gauge(
    "internalign_model_loaded",
    "Whether the machine learning model is loaded"
)


def load_model():
    global model

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    model = joblib.load(MODEL_PATH)
    MODEL_LOADED.set(1)


@app.on_event("startup")
def startup_event():
    load_model()


class PredictionInput(BaseModel):
    skill_match: float
    domain_match: float
    degree_match: float
    year_match: float
    experience_match: float


@app.middleware("http")
async def prometheus_monitoring(request: Request, call_next):
    start_time = time.time()

    response = await call_next(request)

    # Do not count Prometheus scraping requests themselves
    if request.url.path != "/metrics":
        duration = time.time() - start_time

        REQUEST_COUNT.labels(
            method=request.method,
            endpoint=request.url.path,
            status=str(response.status_code)
        ).inc()

        REQUEST_LATENCY.labels(
            method=request.method,
            endpoint=request.url.path
        ).observe(duration)

    return response


@app.get("/")
def home():
    return {
        "message": "InternAlign AI API is running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy" if model is not None else "unhealthy",
        "model_loaded": model is not None
    }


@app.get("/model-info")
def model_info():
    return {
        "model_name": "InternAlignSuitability",
        "model_version": "1",
        "model_loaded": model is not None
    }


@app.get("/metrics")
def metrics():
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST
    )


@app.post("/predict")
def predict(data: PredictionInput):
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded"
        )

    features = [[
        data.skill_match,
        data.domain_match,
        data.degree_match,
        data.year_match,
        data.experience_match
    ]]

    try:
        prediction = int(model.predict(features)[0])

        probability = None

        if hasattr(model, "predict_proba"):
            probability = float(
                model.predict_proba(features)[0][1]
            )

        return {
            "prediction": prediction,
            "suitability": (
                "Suitable" if prediction == 1
                else "Not Suitable"
            ),
            "illustrative_score": probability
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
