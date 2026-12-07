import json
from pathlib import Path
import sys

from fastapi.testclient import TestClient
import numpy as np
import pytest

LAB10_SRC = Path(__file__).resolve().parents[1] / "src"
LAB07_SRC = Path(__file__).resolve().parents[2] / "lab07" / "src"
sys.path.insert(0, str(LAB10_SRC))
sys.path.insert(0, str(LAB07_SRC))

from app import app, preprocess_image, softmax
from models_data import get_loaders


# 1. Preprocessing Unit Tests
def test_preprocess_valid_shape_and_dtype():
    img = [[0.5 for _ in range(28)] for _ in range(28)]
    tensor = preprocess_image(img)
    assert tensor.shape == (1, 1, 28, 28)
    assert tensor.dtype == np.float32


def test_preprocess_rejects_bad_shape_and_range():
    with pytest.raises(ValueError, match="shape"):
        preprocess_image([[0.0] * 14 for _ in range(14)])
    with pytest.raises(ValueError, match="within"):
        preprocess_image([[99.0] * 28 for _ in range(28)])
    with pytest.raises(ValueError, match="NaN"):
        bad = [[0.0] * 28 for _ in range(28)]
        bad[0][0] = float("nan")
        preprocess_image(bad)


def test_softmax_sums_to_one():
    probs = softmax(np.array([[2.0, 1.0, 0.1]], dtype=np.float32))
    assert np.isclose(probs.sum(), 1.0, atol=1e-6)


# 2. FastAPI Endpoint & Validation Tests
def test_health_and_predict_endpoints(tmp_path, monkeypatch):
    log_file = tmp_path / "test_requests.jsonl"
    monkeypatch.setenv("REQUEST_LOG_PATH", str(log_file))

    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["model_loaded"] is True

        valid_img = np.zeros((28, 28), dtype=np.float32).tolist()
        res = client.post("/predict", json={"image": valid_img})
        assert res.status_code == 200
        body = res.json()
        assert 0 <= body["predicted_class"] <= 9
        assert len(body["probabilities"]) == 10
        assert abs(sum(body["probabilities"]) - 1.0) < 1e-4

        # Verify request was logged to JSONL
        lines = log_file.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 1
        entry = json.loads(lines[0])
        assert {"timestamp", "input_hash", "prediction", "confidence", "latency_ms"}.issubset(entry.keys())


def test_predict_returns_400_on_invalid_inputs(tmp_path, monkeypatch):
    monkeypatch.setenv("REQUEST_LOG_PATH", str(tmp_path / "err_requests.jsonl"))
    with TestClient(app) as client:
        # Wrong shape (10x10)
        r1 = client.post("/predict", json={"image": [[0.0] * 10 for _ in range(10)]})
        assert r1.status_code == 400

        # Out of normalized range (255.0)
        r2 = client.post("/predict", json={"image": [[255.0] * 28 for _ in range(28)]})
        assert r2.status_code == 400


# 3. Model Regression Test (Fixed 1,000 Test Images >= Lab 8 Acc 0.9210 - 0.02 = 0.9010)
def test_regression_accuracy_on_1000_test_images(tmp_path, monkeypatch):
    monkeypatch.setenv("REQUEST_LOG_PATH", str(tmp_path / "reg_requests.jsonl"))
    _, _, test_loader = get_loaders(batch_size=100, num_workers=0, seed=42)

    images, labels = [], []
    for xb, yb in test_loader:
        images.append(xb.numpy())
        labels.append(yb.numpy())
        if sum(len(y) for y in labels) >= 1000:
            break
    x_1000 = np.concatenate(images, axis=0)[:1000]
    y_1000 = np.concatenate(labels, axis=0)[:1000]

    correct = 0
    with TestClient(app) as client:
        for i in range(1000):
            resp = client.post("/predict", json={"image": x_1000[i, 0].tolist()})
            assert resp.status_code == 200
            if resp.json()["predicted_class"] == int(y_1000[i]):
                correct += 1

    acc = correct / 1000.0
    threshold = 0.9900  # Deliberate CI failure demo
    assert acc >= threshold, f"Regression failed: accuracy {acc:.4f} < {threshold:.4f}"
