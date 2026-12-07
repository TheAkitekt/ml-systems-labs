# Lab 9: Benchmarking and Acceleration Concepts

- **Student Name:** Brendon Chisakuwana
- **Student ID:** 70491
- **Hardware SUT:** Intel Core i5-14400F (10 cores / 16 logical threads, theoretical FP32 peak ~`675.2 GFLOP/s`, DDR5-4800 peak bandwidth `76.8 GB/s`)
- **Pre-Measurement Protocol:** Locked in `lab09/protocol.md` prior to data collection (`warmup=10`, `reps=100`, `seed=42`).

---

## 1. Single-Sample Latency Percentiles & Cold-Start Analysis
Plot saved in `lab09/results/latency_hist.png`.

| Cold Start (ms) | p50 (ms) | p95 (ms) | p99 (ms) | Mean (ms) | Std Dev (ms) | Cold vs. p50 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 4.8275 | 0.6017 | 0.7614 | 0.8611 | 0.6276 | 0.1310 | `8.02x` |

- **Cold-Start Effect:** The very first inference pass (`4.8275 ms`) is **`8.02x` slower** than steady-state `p50` (`0.6017 ms`) due to one-time lazy initialization of oneDNN/MKL-DNN convolution primitives, memory page faults, and cold CPU instruction/data caches.

---

## 2. Throughput vs. Batch Size Scaling
Plot saved in `lab09/results/batch_throughput.png`.

| Batch Size | p50 (ms) | p95 (ms) | Throughput (samples/s) |
| :---: | :---: | :---: | :---: |
| 1 | 0.6545 | 0.8811 | 1,527.8 |
| 2 | 0.7840 | 1.0501 | 2,551.0 |
| 4 | 1.0109 | 1.1362 | 3,956.9 |
| 8 | 1.0773 | 1.2759 | 7,425.6 |
| 16 | 1.6750 | 2.4969 | 9,552.0 |
| 32 | 2.8442 | 3.1683 | 11,250.8 |
| **64** | **5.3775** | **5.8376** | **11,901.3 (Peak)** |
| 128 | 11.2511 | 12.2041 | 11,376.7 |

- **Saturation Point:** Throughput scales steeply up to **Batch Size 64 (`11,901.3 samples/s`)**, where it stops improving and plateaus/dips slightly at Batch Size 128 (`11,376.7 samples/s`) because intermediate activation tensors spill out of L2/L3 cache into main DRAM and all compute units are already saturated.

---

## 3. CPU Thread Scaling vs. Ideal Linear Speedup
Plot saved in `lab09/results/thread_scaling.png`.

| Threads | p50 B=1 (ms) | Speedup B=1 | p50 B=128 (ms) | Speedup B=128 | Ideal Linear Speedup |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 0.5885 | 1.00x | 51.0926 | 1.00x | 1x |
| 2 | 0.5157 | 1.14x | 27.0357 | 1.89x | 2x |
| 4 | 0.5422 | 1.09x | 17.1033 | 2.99x | 4x |
| 8 | 0.5938 | 0.99x | 12.4248 | 4.11x | 8x |
| 16 | 0.5771 | 1.02x | 11.5824 | 4.41x | 16x |

- **Analysis:** For **Batch=1**, thread scaling stays flat (~`1.0x`) because single-image tensor work is too small to amortize OpenMP barrier synchronization overhead. For **Batch=128**, speedup tracks nearly linearly at 2 threads (`1.89x`) and reaches `4.41x` at 16 logical threads—sub-linear due to Amdahl's Law, hybrid P-core/E-core heterogeneity on the i5-14400F, and shared DRAM bandwidth contention.

---

## 4. Roofline Classification (GEMM vs. Element-Wise Vector Add)
Roofline plot saved in `lab09/results/roofline_plot.png`. Ridge point of the i5-14400F: $\text{OI}_{\text{ridge}} = 675.2\text{ GFLOP/s} / 76.8\text{ GB/s} \approx 8.79\text{ FLOP/byte}$.

| Workload | Op Intensity (FLOP/byte) | Median (ms) | Achieved GFLOP/s | Achieved BW (GB/s) | Classification |
| :--- | :---: | :---: | :---: | :---: | :--- |
| GEMM 128×128 | 21.33 | 0.0493 | 85.16 | — | **Compute-bound** (dispatch/cache overhead limited) |
| GEMM 256×256 | 42.67 | 0.1186 | 282.92 | — | **Compute-bound** |
| GEMM 512×512 | 85.33 | 0.5042 | 532.35 | — | **Compute-bound** |
| GEMM 1024×1024 | 170.67 | 4.4187 | 486.00 | — | **Compute-bound** |
| GEMM 2048×2048 | 341.33 | 26.3667 | **651.57 (96.5% peak)** | — | **Compute-bound** |
| Vector Add (`N=16M`) | **0.0833** | 5.8256 | 2.75 (0.4% peak) | **32.96** | **Memory-bound** |

- **Classification Rationale:** Dense GEMM has high operational intensity ($n/6 \ge 21.33\text{ FLOP/byte} > \text{OI}_{\text{ridge}}$), reaching **`651.57 GFLOP/s` (`96.5%` of theoretical FP32 peak)** at `2048×2048`—strictly **compute-bound**. Conversely, element-wise `a + b` performs 1 FLOP per 12 bytes moved ($\text{OI} = 0.0833\text{ FLOP/byte} \ll \text{OI}_{\text{ridge}}$), stalling at `2.75 GFLOP/s` while saturating practical DRAM streaming bandwidth (`32.96 GB/s`)—strictly **memory-bound**.

---

## 5. Energy & Carbon Footprint Estimates (CodeCarbon, Grid: `POL`)

| Workload | Duration (s) | Energy Consumed (kWh) | Estimated Emissions ($\text{kgCO}_2\text{eq}$) |
| :--- | :---: | :---: | :---: |
| Training (1 epoch, 60k samples, CPU) | 19.301 | `3.479370e-04` | `2.203234e-04` |
| Inference (1 pass, 10k samples, CPU) | 1.925 | `3.686440e-05` | `2.334357e-05` |

- **Why These Are Estimates (Reddi §§12.8 & 18.3):**
  1. Without hardware RAPL/power-meter access or isolated server telemetry, CodeCarbon estimates CPU power from TDP tables (`~65 W` for i5-14400F) scaled by utilization rather than direct wall-socket wattage.
  2. Regional grid carbon intensity (`POL`) uses an annual average emission factor rather than real-time marginal electricity generation mix (coal vs. renewables at 23:00 CET).
  3. System-wide overhead (DRAM, motherboard, PSU efficiency, cooling, and embodied hardware carbon) is excluded.

---

## 6. Statistically Honest Comparison: PyTorch vs. ONNX Runtime

| Batch Size | Runtime | p50 (ms) | p95 (ms) | p99 (ms) | Mean ± Std (ms) | Signal-to-Noise (`|\Delta\mu| / \sigma_{\text{pooled}}`) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | PyTorch CPU | 0.5994 | 0.7438 | 0.9207 | `0.6202 ± 0.0776` | **`9.23x` std (Exceeds noise)** |
| 1 | ONNX Runtime CPU | **0.0880** | **0.1013** | **0.1701** | **`0.0929 ± 0.0226`** | **`6.8x` faster p50** |
| 128 | PyTorch CPU | 11.8668 | 13.2242 | 16.8218 | `12.0378 ± 1.1534` | **`10.28x` std (Exceeds noise)** |
| 128 | ONNX Runtime CPU | **3.5233** | **3.8564** | **4.1639** | **`3.5390 ± 0.1950`** | **`3.37x` faster p50** |

- **Conclusion:** ONNX Runtime's speedup (`6.8x` at B=1, `3.37x` at B=128) far exceeds run-to-run measurement noise (`9.23x` and `10.28x` pooled standard deviations) because ONNX Runtime eliminates Python dispatcher overhead and fuses graph operators ahead of time.
