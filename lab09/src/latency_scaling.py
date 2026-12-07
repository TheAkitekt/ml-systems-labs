import os
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

LAB07_SRC = Path(__file__).resolve().parents[2] / "lab07" / "src"
sys.path.insert(0, str(LAB07_SRC))
from models_data import TeacherCNN, set_seeds


def time_inference(model: torch.nn.Module, x: torch.Tensor, warmup: int = 10, reps: int = 100) -> np.ndarray:
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(x)
        times_ms = []
        for _ in range(reps):
            t0 = time.perf_counter()
            _ = model(x)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
    return np.array(times_ms, dtype=np.float64)


def main() -> None:
    set_seeds(42)
    lab09_dir = Path(__file__).resolve().parents[1]
    results_dir = lab09_dir / "results"
    ckpt_path = lab09_dir.parent / "lab07" / "results" / "teacher_dense.pt"

    # 1. Cold-Start vs. Warm Single-Sample Latency (B=1, warmup=10, reps=100)
    model = TeacherCNN().eval()
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    x1 = torch.randn(1, 1, 28, 28)

    with torch.no_grad():
        t0 = time.perf_counter()
        _ = model(x1)
        cold_start_ms = (time.perf_counter() - t0) * 1000.0

    lat_b1 = time_inference(model, x1, warmup=10, reps=100)
    p50, p95, p99 = np.percentile(lat_b1, [50, 95, 99])
    summary_b1 = pd.DataFrame([{
        "cold_start_ms": round(cold_start_ms, 4),
        "p50_ms": round(float(p50), 4),
        "p95_ms": round(float(p95), 4),
        "p99_ms": round(float(p99), 4),
        "mean_ms": round(float(lat_b1.mean()), 4),
        "std_ms": round(float(lat_b1.std()), 4),
        "cold_vs_p50_x": round(cold_start_ms / float(p50), 2),
    }])
    summary_b1.to_csv(results_dir / "single_sample_latency.csv", index=False)
    print("=== Single-Sample Latency (B=1) ===")
    print(summary_b1.to_string(index=False))

    # Histogram of single-sample latencies
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.hist(lat_b1, bins=20, color="#1f77b4", edgecolor="black", alpha=0.8)
    ax.axvline(p50, color="green", linestyle="--", linewidth=1.6, label=f"p50 = {p50:.3f} ms")
    ax.axvline(p95, color="orange", linestyle="--", linewidth=1.6, label=f"p95 = {p95:.3f} ms")
    ax.axvline(p99, color="red", linestyle="--", linewidth=1.6, label=f"p99 = {p99:.3f} ms")
    ax.set_title(f"Single-Sample Latency Distribution (Cold Start = {cold_start_ms:.3f} ms)")
    ax.set_xlabel("Latency (ms)")
    ax.set_ylabel("Count (out of 100 runs)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(results_dir / "latency_hist.png", dpi=150)
    plt.close(fig)

    # 2. Throughput vs. Batch Size [1, 2, 4, 8, 16, 32, 64, 128]
    batch_sizes = [1, 2, 4, 8, 16, 32, 64, 128]
    batch_rows = []
    for bs in batch_sizes:
        xb = torch.randn(bs, 1, 28, 28)
        t_arr = time_inference(model, xb, warmup=10, reps=100)
        med_ms = float(np.percentile(t_arr, 50))
        sps = bs / (med_ms / 1000.0)
        batch_rows.append({
            "batch_size": bs,
            "p50_ms": round(med_ms, 4),
            "p95_ms": round(float(np.percentile(t_arr, 95)), 4),
            "throughput_samples_per_sec": round(sps, 1),
        })
    df_batch = pd.DataFrame(batch_rows)
    df_batch.to_csv(results_dir / "batch_throughput.csv", index=False)
    print("\n=== Throughput vs. Batch Size ===")
    print(df_batch.to_string(index=False))

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(df_batch["batch_size"], df_batch["throughput_samples_per_sec"], marker="o", linewidth=2, color="#2ca02c")
    ax.set_xscale("log", base=2)
    ax.set_xticks(batch_sizes)
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_title("CPU Inference Throughput vs. Batch Size (i5-14400F)")
    ax.set_xlabel("Batch Size")
    ax.set_ylabel("Throughput (samples / sec)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(results_dir / "batch_throughput.png", dpi=150)
    plt.close(fig)

    # 3. CPU Thread Scaling [1, 2, 4, 8, max=16]
    max_threads = os.cpu_count() or 16
    thread_counts = [t for t in [1, 2, 4, 8, max_threads] if t <= max_threads]
    x128 = torch.randn(128, 1, 28, 28)
    thread_rows = []
    base_b1, base_b128 = None, None

    for nt in thread_counts:
        torch.set_num_threads(nt)
        t_b1 = float(np.percentile(time_inference(model, x1, warmup=10, reps=100), 50))
        t_b128 = float(np.percentile(time_inference(model, x128, warmup=10, reps=100), 50))
        if base_b1 is None:
            base_b1, base_b128 = t_b1, t_b128
        thread_rows.append({
            "threads": nt,
            "p50_b1_ms": round(t_b1, 4),
            "speedup_b1": round(base_b1 / t_b1, 2),
            "p50_b128_ms": round(t_b128, 4),
            "speedup_b128": round(base_b128 / t_b128, 2),
            "ideal_speedup": nt,
        })

    # Restore default thread count
    torch.set_num_threads(max_threads)
    df_threads = pd.DataFrame(thread_rows)
    df_threads.to_csv(results_dir / "thread_scaling.csv", index=False)
    print("\n=== CPU Thread Scaling ===")
    print(df_threads.to_string(index=False))

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(df_threads["threads"], df_threads["ideal_speedup"], linestyle="--", color="gray", label="Ideal Linear Speedup")
    ax.plot(df_threads["threads"], df_threads["speedup_b128"], marker="o", linewidth=2, color="#1f77b4", label="Achieved Speedup (Batch=128)")
    ax.plot(df_threads["threads"], df_threads["speedup_b1"], marker="s", linewidth=2, color="#ff7f0e", label="Achieved Speedup (Batch=1)")
    ax.set_xticks(thread_counts)
    ax.set_title("CPU Thread Scaling vs. Ideal Linear Speedup (i5-14400F)")
    ax.set_xlabel("PyTorch Intra-Op Threads")
    ax.set_ylabel("Speedup over 1 Thread (x)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(results_dir / "thread_scaling.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
