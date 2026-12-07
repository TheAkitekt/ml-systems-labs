# Lab 8: Quantization and Export

- **Student Name:** Brendon Chisakuwana
- **Student ID:** 70491
- **Quantization Backend:** `fbgemm` (x86_64 CPU)

---

## 1. Manual Tensor Quantization (Per-Tensor vs. Per-Channel)
Symmetric quantization ($\text{scale} = \max(|w|) / q_{\max}$, $\text{zero\_point} = 0$) was applied to `conv2.weight` (`shape=(64, 32, 3, 3)`, `min=-0.4871`, `max=0.3961`) from `teacher_dense.pt` at 8-bit, 4-bit, and 2-bit precisions:

| Precision | Per-Tensor MSE | Per-Channel MSE | Error Reduction |
| :--- | :---: | :---: | :---: |
| 8-bit (`qmax=127`) | `1.231863e-06` | `4.132253e-07` | `2.98x` |
| 4-bit (`qmax=7`) | `4.092684e-04` | `1.348208e-04` | `3.04x` |
| 2-bit (`qmax=1`) | `5.549094e-03` | `4.089729e-03` | `1.36x` |

**Analysis:**
- Reducing bit width from 8-bit to 4-bit increases reconstruction MSE by ~332x (per-tensor), and dropping to 2-bit increases MSE by ~4,505x because only 3 discrete levels (`-1, 0, +1`) remain.
- **Per-channel scaling** cuts MSE by **~3x** at 8-bit and 4-bit because convolutional output filters have different dynamic ranges; a single outlier filter no longer forces smaller filters to lose resolution.

---

## 2. Dynamic PTQ, Static PTQ & ONNX Export Validation
Static PTQ fused `Conv2d + ReLU` and `Linear + ReLU` blocks and calibrated activation ranges on **512 random training images** (4 batches of 128).

| Variant | Backend | Size (MB) | Latency B=1 (ms) | Latency B=128 (ms) | Test Acc |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Teacher FP32 (PyTorch) | `cpu-fp32` | 3.8086 | 0.5669 | 11.5916 | 0.9210 |
| Teacher Dynamic INT8 (Linear) | `fbgemm` | 1.2219 | 0.7198 | 10.7543 | 0.9208 |
| Teacher Static INT8 (Conv+Linear) | `fbgemm` | 0.9678 | 0.3900 | 4.6089 | 0.9204 |
| Teacher FP32 (ONNX Runtime) | `onnxruntime-cpu` | 3.8067 | 0.0941 | 3.5141 | 0.9210 |

- **Why Calibration Data Must Represent Real Inputs:** Static PTQ freezes activation `scale` and `zero_point` statistics from the calibration pass. If the calibration subset lacks representative class/intensity distributions (e.g., only dark backgrounds or a single class), real test activations either clip at `qmin`/`qmax` or suffer severe rounding noise, degrading accuracy.
- **ONNX Numerical Agreement:** Exported `teacher_fp32.onnx` (opset 17) passed `onnx.checker.check_model` with maximum absolute output difference **`5.722046e-06`** vs. PyTorch (well below the `1e-4` threshold) and reduced single-sample CPU latency from `0.5669 ms` to **`0.0941 ms`** (`6.0x` speedup).

---

## 3. Seven-Variant Compression & Quantization Comparison
Trade-off plots are saved in `lab08/results/quant_tradeoff.png`.

| Variant | Size (MB) | Latency B=1 (ms) | Latency B=128 (ms) | Test Acc |
| :--- | :---: | :---: | :---: | :---: |
| 1. Baseline Teacher (FP32) | 3.8086 | 0.5870 | 11.5809 | 0.9210 |
| 2. Pruned 50% Struct (FP32) | 0.9569 | 0.4637 | 4.2666 | 0.9254 |
| 3. Distilled Student (FP32) | 0.3830 | 0.3184 | 3.6880 | 0.9065 |
| 4. Dynamic Quant (INT8 Lin) | 1.2218 | 0.7621 | 11.1002 | 0.9208 |
| 5. Static Quant (INT8 Full) | 0.9676 | 0.4186 | 4.4874 | 0.9206 |
| 6. Pruned 50% + Static INT8 | 0.2514 | 0.3642 | 2.4000 | 0.9247 |
| 7. Distilled + Static INT8 | 0.1054 | 0.2487 | 2.0585 | 0.9060 |

### Deployment Variant Selection by Target Platform
- **Cloud (High-Throughput Server):** **Variant 2 (`Pruned 50% Struct FP32`)** or **Teacher FP32 exported to ONNX Runtime** — achieves peak accuracy (`92.54%`) and high batch throughput (`4.27 ms` / `3.51 ms` at B=128) where disk size (`~1–3.8 MB`) is unconstrained.
- **Edge (Local Gateway / Raspberry Pi CPU):** **Variant 6 (`Pruned 50% + Static INT8`)** — achieves **`92.47%` accuracy** (`+0.37%` above baseline) in **`0.2514 MB`** (`15.1x` smaller) and **`0.3642 ms`** B=1 latency, delivering the best accuracy-to-efficiency Pareto frontier.
- **Mobile (iOS / Android App):** **Variant 6 (`Pruned 50% + Static INT8`)** (re-quantized with `qnnpack` for ARM NEON) — keeps footprint under `0.3 MB` for fast OTA updates while preserving `92.47%` accuracy.
- **TinyML (Microcontroller / Strict SRAM Budget < 150 KB):** **Variant 7 (`Distilled + Static INT8`)** — fits inside **`0.1054 MB` (`108 KB`)** with the fastest B=1 latency (`0.2487 ms`) while holding `90.60%` accuracy.
