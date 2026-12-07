# Lab 9 Controlled Benchmark Protocol (Pre-Measurement)

- **Student Name:** Brendon Chisakuwana
- **Student ID:** 70491
- **Status:** Locked prior to running benchmark scripts

## 1. Benchmark Components (Reddi §12.4 Checklist)
1. **System Under Test (SUT):**
   - **Model:** `TeacherCNN` (FP32 PyTorch baseline from Lab 7/8, input shape `(B, 1, 28, 28)`) and exported `teacher_fp32.onnx` (ONNX Runtime `CPUExecutionProvider`).
   - **Software Stack:** Python `.venv` in `D:\ML\ml-systems-labs`, PyTorch CPU, ONNX Runtime CPU, Windows OS.
2. **Workload & Input Specification:**
   - **Primary Workload:** Single-sample (`batch_size=1`) synthetic/Fashion-MNIST FP32 tensor inference on CPU.
   - **Scaling Workloads:** Batch-size sweep `[1, 2, 4, 8, 16, 32, 64, 128]`, CPU intra-op thread sweep `[1, 2, 4, 8, max_logical_cores]`, dense GEMM `[128..2048]`, and FP32 vector addition.
   - **Random Seed:** `42` across Python, NumPy, and PyTorch.
3. **Metrics & Statistical Reporting:**
   - **Single-Sample Latency:** Cold-start first-run latency (measured separately before warm-up) + `p50`, `p95`, `p99`, mean, and standard deviation across `100` timed repetitions after `10` warm-up iterations (`time.perf_counter()`).
   - **Throughput:** Samples per second (`batch_size / median_latency_s`) across batch sizes.
   - **Thread Scaling:** Speedup $S(p) = T(1) / T(p)$ compared against ideal linear scaling $S_{\text{ideal}}(p) = p$.
   - **Roofline Metrics:** Achieved GFLOP/s ($2n^3 / t$) and achieved memory bandwidth in GB/s ($12N / t$).
   - **Energy & Carbon:** Estimated kWh and $\text{kgCO}_2\text{eq}$ via `codecarbon` (`OfflineEmissionsTracker`, ISO country code `POL`) for 1 training epoch and 1 inference pass.
4. **Controlled Execution Environment:**
   - Device plugged into AC power (Windows High Performance / Best Performance power mode).
   - Background browsers, heavy IDEs/apps, and GPU tasks closed prior to execution.
   - `torch.no_grad()` and `model.eval()` enforced; deterministic seed `42` set before each experiment.
