# Lab 10: Deployment and MLOps

- **Student Name:** Brendon Chisakuwana
- **Student ID:** 70491
- **Selected Model Artifact:** `lab08/results/teacher_fp32.onnx` (`3.8067 MB`, Lab 8 test accuracy = `0.9210`, regression gate = `0.9010`)
- **Service:** FastAPI (`lab10/src/app.py`) loading the ONNX Runtime session once via lifespan startup, exposing `GET /health` and `POST /predict`.

---

## 1. Input / Output Contract & Test Suite (`pytest`)
- **Input Schema:** JSON `{"image": [[...]]}` containing a `28×28` grayscale `float32` normalized array with pixel values strictly within `[-5.0, 5.0]`. Invalid shapes, NaNs/Infs, or out-of-range pixel values return HTTP `400`.
- **Output Schema:** JSON containing `predicted_class` (`0–9`), `confidence`, `probabilities` (10 softmax floats summing to `1.0`), and `latency_ms`.
- **Automated Tests (`lab10/tests/test_service.py`):**
  1. Preprocessing unit tests (shape, dtype, range bounds, NaN rejection, softmax normalization).
  2. API integration tests via `TestClient` (`/health`, `/predict`, HTTP `400` validation errors, JSONL request logging).
  3. Regression test on 1,000 fixed Fashion-MNIST test images enforcing accuracy $\ge 0.9010$ (`0.9210 - 0.02`).

---

## 2. Online Concurrency Load Test (Locust) vs. Offline Benchmark (Lab 9)
Measured over 6-second headless Locust runs against `uvicorn` on `127.0.0.1:8000` (`0` failures across all concurrency levels):

| Concurrency | Requests | Failures | Throughput (RPS) | Online p50 (ms) | Online p95 (ms) | Online p99 (ms) | Ratio vs. Offline ORT p50 (`0.0880 ms`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 2,115 | 0 | 422.5 | 2.0 | 3.0 | 3.0 | `22.7x` |
| 10 | 3,804 | 0 | 761.1 | 13.0 | 15.0 | 17.0 | `147.7x` |
| 50 | 3,935 | 0 | **783.4 (Peak)** | 61.0 | 70.0 | 79.0 | `693.2x` |
| 100 | 3,615 | 0 | 722.3 | 130.0 | 150.0 | 340.0 | `1477.3x` |

- **Online vs. Offline Comparison:** Offline single-sample ONNX Runtime inference took `0.0880 ms` (`p50`) in Lab 9, whereas online HTTP `p50` at concurrency `1` is `2.0 ms` (`22.7x` higher) due to TCP loopback sockets, HTTP/JSON serialization of 784 floats, Pydantic validation, and synchronous JSONL disk writes. Throughput peaks around concurrency `50` (`783.4 RPS`); at concurrency `100`, single-worker event-loop queuing pushes `p50` to `130 ms` and `p99` tail latency to `340 ms`.

---

## 3. Monitoring, Drift Detection & Retraining Policy
Every `/predict` call appends `timestamp`, `input_hash`, `input_mean`, `input_std`, `prediction`, `confidence`, and `latency_ms` to `lab10/logs/requests.jsonl`.

### Input Drift Simulation (`lab10/logs/drift_alerts.jsonl`)
Comparing 250-sample windows against the training reference distribution (`ref_mean = -0.0186`) using two-sample Kolmogorov-Smirnov (`scipy.stats.ks_2samp`) and Population Stability Index (`PSI`), with alert thresholds `p < 0.01` or `PSI > 0.2`:

| Traffic Window | Samples | Window Mean | KS Statistic | KS p-value | PSI | Alert Triggered |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Window 1: Normal Test Traffic | 250 | `0.0224` | `0.0880` | `2.8811e-01` | `0.0948` | `False` |
| Window 2: Simulated Covariate Shift (`+0.85`) | 250 | `0.8724` | `0.7880` | `2.5534e-77` | `9.6841` | **`True`** |

### Retraining Trigger Policy
Automated retraining on freshly labeled production samples is triggered when **either** condition holds:
1. **Sustained Input Drift:** A KS-test (`p < 0.01`) or PSI (`> 0.2`) drift alert persists for **3 consecutive days** (preventing transient noise spikes from triggering unnecessary pipeline runs).
2. **Quality Degradation:** Rolling 7-day ground-truth evaluation accuracy drops by **more than 5 percentage points** (`> 0.05`) below the production baseline (`0.9210` $\rightarrow$ `< 0.8710`).

---

## 4. Hidden Technical Debt Analysis (Reddi §13.3)
1. **Pipeline Jungle & Training-Serving Skew:** Normalization statistics (`mean=0.2860, std=0.3530`) and tensor reshaping are hardcoded separately in `lab07/src/models_data.py` and `lab10/src/app.py` rather than packaged inside a single versioned preprocessing artifact. Any future change to image scaling in training will silently break production feature distributions.
2. **Synchronous File-Append Logging & Unbounded Log Growth:** `app.py` opens and appends to `logs/requests.jsonl` synchronously inside the `/predict` request path without log rotation or async batching. Under sustained concurrency (`100+` users), disk I/O contention inflates `p99` tail latency (`340 ms`) and will eventually exhaust disk space.
