from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

LAB10_DIR = Path(__file__).resolve().parents[1]
LAB07_SRC = LAB10_DIR.parent / "lab07" / "src"
sys.path.insert(0, str(LAB10_DIR / "src"))
sys.path.insert(0, str(LAB07_SRC))

from app import app
from models_data import get_loaders


def wait_for_server(url: str, timeout: float = 15.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.25)
    raise RuntimeError("FastAPI server failed to start in time")


def run_locust_sweep(results_dir: Path) -> None:
    env = os.environ.copy()
    env["REQUEST_LOG_PATH"] = str(LAB10_DIR / "logs" / "loadtest_requests.jsonl")
    if Path(env["REQUEST_LOG_PATH"]).exists():
        Path(env["REQUEST_LOG_PATH"]).unlink()

    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app:app", "--app-dir", str(LAB10_DIR / "src"), "--host", "127.0.0.1", "--port", "8000", "--log-level", "error"],
        env=env,
    )
    try:
        wait_for_server("http://127.0.0.1:8000/health")
        concurrencies = [1, 10, 50, 100]
        rows = []
        for u in concurrencies:
            prefix = results_dir / f"locust_u{u}"
            subprocess.run(
                [
                    sys.executable, "-m", "locust",
                    "-f", str(LAB10_DIR / "src" / "locustfile.py"),
                    "--headless",
                    "-u", str(u),
                    "-r", str(u),
                    "-t", "6s",
                    "--host", "http://127.0.0.1:8000",
                    "--csv", str(prefix),
                    "--only-summary",
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            stats_df = pd.read_csv(f"{prefix}_stats.csv")
            agg = stats_df[stats_df["Name"] == "Aggregated"].iloc[0]
            p50 = float(agg.get("50%", agg.get("Median Response Time")))
            p95 = float(agg["95%"])
            p99 = float(agg["99%"])
            rps = float(agg["Requests/s"])
            reqs = int(agg["Request Count"])
            fails = int(agg["Failure Count"])
            rows.append({
                "concurrency": u,
                "requests": reqs,
                "failures": fails,
                "rps": round(rps, 1),
                "p50_ms": round(p50, 2),
                "p95_ms": round(p95, 2),
                "p99_ms": round(p99, 2),
                "vs_offline_ort_p50_x": round(p50 / 0.0880, 1),
            })
        df_load = pd.DataFrame(rows)
        df_load.to_csv(results_dir / "locust_load_test.csv", index=False)
        print("=== Locust Concurrency Load Test (Online FastAPI + ONNX Runtime) ===")
        print(df_load.to_string(index=False))
    finally:
        server.terminate()
        server.wait(timeout=5)


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    quantiles = np.linspace(0, 100, bins + 1)
    edges = np.percentile(expected, quantiles)
    edges[0], edges[-1] = -np.inf, np.inf
    exp_counts, _ = np.histogram(expected, bins=edges)
    act_counts, _ = np.histogram(actual, bins=edges)
    exp_pct = np.clip(exp_counts / len(expected), 1e-6, 1.0)
    act_pct = np.clip(act_counts / len(actual), 1e-6, 1.0)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def run_drift_simulation(results_dir: Path) -> None:
    log_path = LAB10_DIR / "logs" / "requests.jsonl"
    alert_log = LAB10_DIR / "logs" / "drift_alerts.jsonl"
    if log_path.exists():
        log_path.unlink()
    if alert_log.exists():
        alert_log.unlink()

    train_loader, _, test_loader = get_loaders(batch_size=250, num_workers=0, seed=42)
    ref_imgs = next(iter(train_loader))[0].numpy()  # (250, 1, 28, 28)
    ref_means = ref_imgs.reshape(len(ref_imgs), -1).mean(axis=1)

    test_imgs = next(iter(test_loader))[0].numpy()  # (250, 1, 28, 28)
    # Simulated covariate drift: brightness/exposure shift (+0.85 std units) clipped to valid schema [-5, 5]
    drifted_imgs = np.clip(test_imgs + 0.85, -5.0, 5.0)

    os.environ["REQUEST_LOG_PATH"] = str(log_path)
    with TestClient(app) as client:
        for img in test_imgs:
            client.post("/predict", json={"image": img[0].tolist()})
        for img in drifted_imgs:
            client.post("/predict", json={"image": img[0].tolist()})

    entries = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    normal_means = np.array([e["input_mean"] for e in entries[:250]])
    drifted_means = np.array([e["input_mean"] for e in entries[250:]])

    windows = []
    for name, sample_means in [("Window 1: Normal Test Traffic", normal_means), ("Window 2: Simulated Covariate Shift (+0.85)", drifted_means)]:
        ks_res = ks_2samp(ref_means, sample_means)
        psi_val = compute_psi(ref_means, sample_means, bins=10)
        alert = bool(ks_res.pvalue < 0.01 or psi_val > 0.2)
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "window": name,
            "n_samples": len(sample_means),
            "ref_mean": round(float(ref_means.mean()), 4),
            "window_mean": round(float(sample_means.mean()), 4),
            "ks_stat": round(float(ks_res.statistic), 4),
            "ks_pvalue": float(f"{ks_res.pvalue:.4e}"),
            "psi": round(psi_val, 4),
            "alert_triggered": alert,
        }
        windows.append(record)
        with alert_log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    df_drift = pd.DataFrame(windows)
    df_drift.to_csv(results_dir / "drift_report.csv", index=False)
    print("\n=== Input Drift Detection (KS Test & PSI) ===")
    print(df_drift.to_string(index=False))


if __name__ == "__main__":
    res_dir = LAB10_DIR / "results"
    run_locust_sweep(res_dir)
    run_drift_simulation(res_dir)
