import os
import sys
import time
from pathlib import Path

from codecarbon import OfflineEmissionsTracker
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn as nn

LAB07_SRC = Path(__file__).resolve().parents[2] / "lab07" / "src"
sys.path.insert(0, str(LAB07_SRC))
from models_data import TeacherCNN, get_loaders, set_seeds


def run_roofline(results_dir: Path) -> None:
    # Intel Core i5-14400F (6 P-cores up to 4.7 GHz + 4 E-cores up to 3.5 GHz, AVX2 FMA: 16 FP32 FLOPs/cycle/core)
    # Theoretical FP32 Peak ~ (6 * 4.7 + 4 * 3.5) * 16 = 675.2 GFLOP/s
    # Published Max Memory Bandwidth (DDR5-4800 dual-channel) = 76.8 GB/s (DDR4-3200 = 51.2 GB/s)
    peak_gflops = 675.2
    peak_bw_gbs = 76.8

    sizes = [128, 256, 512, 1024, 2048]
    gemm_rows = []
    for n in sizes:
        a = torch.randn(n, n, dtype=torch.float32)
        b = torch.randn(n, n, dtype=torch.float32)
        for _ in range(5):
            _ = a @ b
        reps = 50 if n <= 512 else 15
        times = []
        for _ in range(reps):
            t0 = time.perf_counter()
            _ = a @ b
            times.append(time.perf_counter() - t0)
        med_s = float(np.median(times))
        flops = 2.0 * (n ** 3)
        achieved_gflops = (flops / med_s) / 1e9
        # Operational intensity for dense GEMM: 2n^3 FLOPs / (3 * 4 * n^2 bytes) = n / 6 FLOP/byte
        oi = n / 6.0
        gemm_rows.append({
            "workload": f"GEMM {n}x{n}",
            "op_intensity_flop_per_byte": round(oi, 2),
            "median_ms": round(med_s * 1000.0, 4),
            "achieved_gflops": round(achieved_gflops, 2),
            "pct_peak_compute": round(100.0 * achieved_gflops / peak_gflops, 1),
            "regime": "Memory/Cache-bound" if oi < (peak_gflops / peak_bw_gbs) else "Compute-bound",
        })

    # Element-wise vector add: c = a + b (2 reads + 1 write = 3 * 4 bytes per FP32 element)
    n_vec = 16_000_000  # ~64 MB per tensor (exceeds L3 cache to measure DRAM bandwidth)
    va = torch.randn(n_vec, dtype=torch.float32)
    vb = torch.randn(n_vec, dtype=torch.float32)
    for _ in range(5):
        _ = va + vb
    add_times = []
    for _ in range(30):
        t0 = time.perf_counter()
        _ = va + vb
        add_times.append(time.perf_counter() - t0)
    med_add_s = float(np.median(add_times))
    bytes_moved = 3.0 * 4.0 * n_vec
    achieved_bw = (bytes_moved / med_add_s) / 1e9
    achieved_add_gflops = (n_vec / med_add_s) / 1e9

    df_gemm = pd.DataFrame(gemm_rows)
    df_gemm.to_csv(results_dir / "roofline_gemm.csv", index=False)

    df_add = pd.DataFrame([{
        "workload": f"Vector Add (N={n_vec:,})",
        "op_intensity_flop_per_byte": round(1.0 / 12.0, 4),
        "median_ms": round(med_add_s * 1000.0, 4),
        "achieved_bw_gbs": round(achieved_bw, 2),
        "pct_peak_bw_ddr5": round(100.0 * achieved_bw / peak_bw_gbs, 1),
        "achieved_gflops": round(achieved_add_gflops, 2),
        "regime": "Memory-bound",
    }])
    df_add.to_csv(results_dir / "roofline_vecadd.csv", index=False)

    print("=== Roofline: Dense Matrix Multiplication (FP32) ===")
    print(df_gemm.to_string(index=False))
    print("\n=== Roofline: Element-Wise Vector Add (FP32) ===")
    print(df_add.to_string(index=False))

    # Plot Roofline diagram
    oi_grid = np.logspace(-1.5, 2.6, 200)
    roof = np.minimum(peak_gflops, peak_bw_gbs * oi_grid)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.loglog(oi_grid, roof, color="black", linewidth=2, label=f"Roofline (Peak={peak_gflops} GFLOP/s, BW={peak_bw_gbs} GB/s)")
    ax.scatter(df_gemm["op_intensity_flop_per_byte"], df_gemm["achieved_gflops"], color="#1f77b4", s=70, zorder=5, label="GEMM [128..2048]")
    for _, r in df_gemm.iterrows():
        ax.annotate(r["workload"].replace("GEMM ", ""), (r["op_intensity_flop_per_byte"], r["achieved_gflops"]), xytext=(4, 4), textcoords="offset points", fontsize=8)
    ax.scatter([1.0 / 12.0], [achieved_add_gflops], color="#d62728", s=80, marker="^", zorder=5, label="Vector Add (Memory-Bound)")
    ax.set_title("Empirical Roofline Plot (Intel Core i5-14400F)")
    ax.set_xlabel("Operational Intensity (FLOP / Byte)")
    ax.set_ylabel("Achieved Performance (GFLOP / s)")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(results_dir / "roofline_plot.png", dpi=150)
    plt.close(fig)


def run_codecarbon(results_dir: Path, ckpt_path: Path) -> None:
    train_loader, _, test_loader = get_loaders(batch_size=128, num_workers=0, seed=42)
    cpu = torch.device("cpu")

    # 1. One Training Epoch on CPU
    train_model = TeacherCNN().to(cpu)
    opt = torch.optim.Adam(train_model.parameters(), lr=1e-3)
    crit = nn.CrossEntropyLoss()

    tracker_train = OfflineEmissionsTracker(
        country_iso_code="POL",
        project_name="lab09_train_1epoch",
        output_dir=str(results_dir),
        save_to_file=False,
        log_level="error",
    )
    tracker_train.start()
    t0 = time.perf_counter()
    train_model.train()
    for xb, yb in train_loader:
        opt.zero_grad()
        loss = crit(train_model(xb), yb)
        loss.backward()
        opt.step()
    train_s = time.perf_counter() - t0
    train_co2_kg = float(tracker_train.stop() or 0.0)
    train_kwh = float(tracker_train.final_emissions_data.energy_consumed)

    # 2. One Full Test-Set Inference Pass (10,000 samples)
    inf_model = TeacherCNN().to(cpu).eval()
    inf_model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))

    tracker_inf = OfflineEmissionsTracker(
        country_iso_code="POL",
        project_name="lab09_infer_10k",
        output_dir=str(results_dir),
        save_to_file=False,
        log_level="error",
    )
    tracker_inf.start()
    t0 = time.perf_counter()
    with torch.no_grad():
        for xb, _ in test_loader:
            _ = inf_model(xb)
    inf_s = time.perf_counter() - t0
    inf_co2_kg = float(tracker_inf.stop() or 0.0)
    inf_kwh = float(tracker_inf.final_emissions_data.energy_consumed)

    df_cc = pd.DataFrame([
        {
            "workload": "Training (1 epoch, 60k samples, CPU)",
            "duration_s": round(train_s, 3),
            "energy_kwh": f"{train_kwh:.6e}",
            "emissions_kg_co2eq": f"{train_co2_kg:.6e}",
        },
        {
            "workload": "Inference (1 pass, 10k samples, CPU)",
            "duration_s": round(inf_s, 3),
            "energy_kwh": f"{inf_kwh:.6e}",
            "emissions_kg_co2eq": f"{inf_co2_kg:.6e}",
        },
    ])
    df_cc.to_csv(results_dir / "codecarbon_estimates.csv", index=False)
    print("\n=== CodeCarbon Energy & Carbon Estimates (Grid: POL) ===")
    print(df_cc.to_string(index=False))


def run_pt_vs_ort(results_dir: Path, pt_ckpt: Path, onnx_path: Path) -> None:
    set_seeds(42)
    pt_model = TeacherCNN().eval()
    pt_model.load_state_dict(torch.load(pt_ckpt, map_location="cpu", weights_only=True))
    ort_sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = ort_sess.get_inputs()[0].name

    rows = []
    for bs in [1, 128]:
        x_pt = torch.randn(bs, 1, 28, 28)
        x_np = x_pt.numpy()

        with torch.no_grad():
            for _ in range(10):
                _ = pt_model(x_pt)
            pt_times = []
            for _ in range(100):
                t0 = time.perf_counter()
                _ = pt_model(x_pt)
                pt_times.append((time.perf_counter() - t0) * 1000.0)

        for _ in range(10):
            _ = ort_sess.run(None, {in_name: x_np})
        ort_times = []
        for _ in range(100):
            t0 = time.perf_counter()
            _ = ort_sess.run(None, {in_name: x_np})
            ort_times.append((time.perf_counter() - t0) * 1000.0)

        pt_arr = np.array(pt_times)
        ort_arr = np.array(ort_times)
        diff_ms = float(pt_arr.mean() - ort_arr.mean())
        pooled_std = float(np.sqrt((pt_arr.std(ddof=1) ** 2 + ort_arr.std(ddof=1) ** 2) / 2.0))
        snr = abs(diff_ms) / max(pooled_std, 1e-9)

        for label, arr in [("PyTorch CPU", pt_arr), ("ONNX Runtime CPU", ort_arr)]:
            p50, p95, p99 = np.percentile(arr, [50, 95, 99])
            rows.append({
                "batch_size": bs,
                "runtime": label,
                "p50_ms": round(float(p50), 4),
                "p95_ms": round(float(p95), 4),
                "p99_ms": round(float(p99), 4),
                "mean_ms": round(float(arr.mean()), 4),
                "std_ms": round(float(arr.std(ddof=1)), 4),
                "diff_exceeds_noise": f"{snr:.2f}x std ({'YES' if snr > 2.0 else 'NO'})",
            })

    df_cmp = pd.DataFrame(rows)
    df_cmp.to_csv(results_dir / "pytorch_vs_ort.csv", index=False)
    print("\n=== PyTorch vs. ONNX Runtime (Same Protocol: warmup=10, reps=100, seed=42) ===")
    print(df_cmp.to_string(index=False))


def main() -> None:
    set_seeds(42)
    lab09_dir = Path(__file__).resolve().parents[1]
    results_dir = lab09_dir / "results"
    pt_ckpt = lab09_dir.parent / "lab07" / "results" / "teacher_dense.pt"
    onnx_path = lab09_dir.parent / "lab08" / "results" / "teacher_fp32.onnx"

    print("=== Saved Single-Sample Latency Summary ===")
    print(pd.read_csv(results_dir / "single_sample_latency.csv").to_string(index=False))
    print()

    run_roofline(results_dir)
    run_codecarbon(results_dir, pt_ckpt)
    run_pt_vs_ort(results_dir, pt_ckpt, onnx_path)


if __name__ == "__main__":
    main()
