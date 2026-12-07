from contextlib import asynccontextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
import numpy as np
import onnxruntime as ort
from pydantic import BaseModel

LAB10_DIR = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = LAB10_DIR.parent / "lab08" / "results" / "teacher_fp32.onnx"
DEFAULT_LOG_PATH = LAB10_DIR / "logs" / "requests.jsonl"

FASHION_MNIST_MEAN = 0.2860
FASHION_MNIST_STD = 0.3530


def preprocess_image(raw_2d: list[list[float]] | np.ndarray) -> np.ndarray:
    arr = np.asarray(raw_2d, dtype=np.float32)
    if arr.shape != (28, 28):
        raise ValueError(f"Expected input shape (28, 28), got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("Input contains NaN or Inf values")
    if float(arr.min()) < -5.0 or float(arr.max()) > 5.0:
        raise ValueError(f"Normalized pixel values must be within [-5.0, 5.0], got [{arr.min():.3f}, {arr.max():.3f}]")
    return arr.reshape(1, 1, 28, 28)


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


class PredictRequest(BaseModel):
    image: list[Any]


class PredictResponse(BaseModel):
    predicted_class: int
    confidence: float
    probabilities: list[float]
    latency_ms: float


def log_request(log_path: Path, payload: dict[str, Any]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload) + "\n")


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = Path(os.getenv("MODEL_PATH", str(DEFAULT_MODEL_PATH)))
    app.state.log_path = Path(os.getenv("REQUEST_LOG_PATH", str(DEFAULT_LOG_PATH)))
    app.state.model_path = str(model_path)
    app.state.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    app.state.input_name = app.state.session.get_inputs()[0].name
    yield


app = FastAPI(title="Fashion-MNIST ONNX Inference Service", version="1.0.0", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(status_code=400, content={"detail": f"Invalid request payload: {exc.errors()}"})


@app.get("/health")
def health() -> dict[str, Any]:
    loaded = getattr(app.state, "session", None) is not None
    return {
        "status": "ok" if loaded else "uninitialized",
        "model_loaded": loaded,
        "model_path": getattr(app.state, "model_path", None),
        "input_schema": "28x28 grayscale float32 normalized [-5.0, 5.0]",
        "output_schema": "10 class probabilities",
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    t0 = time.perf_counter()
    try:
        tensor = preprocess_image(req.image)
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    logits = app.state.session.run(None, {app.state.input_name: tensor})[0]
    probs = softmax(logits)[0]
    pred_cls = int(np.argmax(probs))
    conf = float(probs[pred_cls])
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 4)

    input_hash = hashlib.sha256(tensor.tobytes()).hexdigest()[:16]
    log_request(
        app.state.log_path,
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "input_hash": input_hash,
            "input_mean": round(float(tensor.mean()), 5),
            "input_std": round(float(tensor.std()), 5),
            "prediction": pred_cls,
            "confidence": round(conf, 5),
            "latency_ms": latency_ms,
        },
    )

    return PredictResponse(
        predicted_class=pred_cls,
        confidence=round(conf, 6),
        probabilities=[round(float(p), 6) for p in probs],
        latency_ms=latency_ms,
    )
