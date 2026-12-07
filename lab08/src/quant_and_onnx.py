import copy
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn as nn
import torch.ao.quantization as tq

LAB07_SRC = Path(__file__).resolve().parents[2] / "lab07" / "src"
sys.path.insert(0, str(LAB07_SRC))
from models_data import TeacherCNN, eval_accuracy, get_loaders, measure_cpu_latency_ms, set_seeds


class QuantizableTeacherCNN(nn.Module):
    def __init__(self, base: TeacherCNN):
        super().__init__()
        self.quant = tq.QuantStub()
        self.conv1 = copy.deepcopy(base.conv1)
        self.relu1 = nn.ReLU()
        self.pool1 = copy.deepcopy(base.pool1)

        self.conv2 = copy.deepcopy(base.conv2)
        self.relu2 = nn.ReLU()
        self.pool2 = copy.deepcopy(base.pool2)

        self.conv3 = copy.deepcopy(base.conv3)
        self.relu3 = nn.ReLU()

        self.flatten = nn.Flatten()
        self.fc1 = copy.deepcopy(base.fc1)
        self.relu4 = nn.ReLU()
        self.fc2 = copy.deepcopy(base.fc2)
        self.dequant = tq.DeQuantStub()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.quant(x)
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.relu3(self.conv3(x))
        x = self.flatten(x)
        x = self.relu4(self.fc1(x))
        x = self.fc2(x)
        return self.dequant(x)


def save_and_size_mb(model: nn.Module, path: Path) -> float:
    torch.save(model.state_dict(), path)
    return round(path.stat().st_size / (1024 ** 2), 4)


def measure_ort_latency_ms(session: ort.InferenceSession, batch_size: int = 1, runs: int = 100) -> float:
    x = np.random.randn(batch_size, 1, 28, 28).astype(np.float32)
    input_name = session.get_inputs()[0].name
    for _ in range(15):
        session.run(None, {input_name: x})
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        session.run(None, {input_name: x})
        times.append((time.perf_counter() - t0) * 1000.0)
    return round(float(np.median(times)), 4)


def main() -> None:
    set_seeds(42)
    lab08_dir = Path(__file__).resolve().parents[1]
    results_dir = lab08_dir / "results"
    teacher_ckpt = lab08_dir.parent / "lab07" / "results" / "teacher_dense.pt"

    backend = "fbgemm" if "fbgemm" in torch.backends.quantized.supported_engines else "qnnpack"
    torch.backends.quantized.engine = backend
    print(f"Quantization Backend: {backend}\n")

    train_loader, _, test_loader = get_loaders(batch_size=128, num_workers=0, seed=42)
    cpu = torch.device("cpu")

    # 1. FP32 Baseline
    base = TeacherCNN()
    base.load_state_dict(torch.load(teacher_ckpt, map_location="cpu", weights_only=True))
    base.eval()
    base_acc = eval_accuracy(base, test_loader, cpu)
    base_mb = save_and_size_mb(base, results_dir / "teacher_fp32.pt")
    base_lat_b1 = measure_cpu_latency_ms(base, batch_size=1, runs=100)
    base_lat_b128 = measure_cpu_latency_ms(base, batch_size=128, runs=20)

    # 2. Dynamic Quantization (quantizes nn.Linear weights to INT8)
    dyn_model = tq.quantize_dynamic(copy.deepcopy(base), {nn.Linear}, dtype=torch.qint8)
    dyn_acc = eval_accuracy(dyn_model, test_loader, cpu)
    dyn_mb = save_and_size_mb(dyn_model, results_dir / "teacher_dynamic_int8.pt")
    dyn_lat_b1 = measure_cpu_latency_ms(dyn_model, batch_size=1, runs=100)
    dyn_lat_b128 = measure_cpu_latency_ms(dyn_model, batch_size=128, runs=20)

    # 3. Static Quantization (Conv + ReLU fusion + calibration on 500 random training images)
    stat_model = QuantizableTeacherCNN(base).eval()
    tq.fuse_modules(
        stat_model,
        [["conv1", "relu1"], ["conv2", "relu2"], ["conv3", "relu3"], ["fc1", "relu4"]],
        inplace=True,
    )
    stat_model.qconfig = tq.get_default_qconfig(backend)
    tq.prepare(stat_model, inplace=True)

    cal_seen = 0
    with torch.no_grad():
        for xb, _ in train_loader:
            stat_model(xb)
            cal_seen += xb.size(0)
            if cal_seen >= 500:
                break
    print(f"Static PTQ calibrated on {cal_seen} training images.")
    tq.convert(stat_model, inplace=True)

    stat_acc = eval_accuracy(stat_model, test_loader, cpu)
    stat_mb = save_and_size_mb(stat_model, results_dir / "teacher_static_int8.pt")
    stat_lat_b1 = measure_cpu_latency_ms(stat_model, batch_size=1, runs=100)
    stat_lat_b128 = measure_cpu_latency_ms(stat_model, batch_size=128, runs=20)

    # 4. ONNX Export & Numerical Agreement Check (< 1e-4)
    onnx_path = results_dir / "teacher_fp32.onnx"
    dummy = torch.randn(1, 1, 28, 28)
    torch.onnx.export(
        base,
        dummy,
        str(onnx_path),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
        opset_version=17,
    )
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    ort_sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    test_x = torch.randn(32, 1, 28, 28)
    with torch.no_grad():
        pt_out = base(test_x).numpy()
    ort_out = ort_sess.run(None, {"input": test_x.numpy()})[0]
    max_diff = float(np.max(np.abs(pt_out - ort_out)))
    print(f"ONNX Max Abs Diff vs PyTorch: {max_diff:.6e} (passes < 1e-4: {max_diff < 1e-4})\n")

    ort_mb = round(onnx_path.stat().st_size / (1024 ** 2), 4)
    ort_lat_b1 = measure_ort_latency_ms(ort_sess, batch_size=1, runs=100)
    ort_lat_b128 = measure_ort_latency_ms(ort_sess, batch_size=128, runs=20)

    correct, total = 0, 0
    for xb, yb in test_loader:
        logits = ort_sess.run(None, {"input": xb.numpy()})[0]
        correct += int((np.argmax(logits, axis=1) == yb.numpy()).sum())
        total += yb.size(0)
    ort_acc = round(correct / total, 4)

    df = pd.DataFrame([
        {"variant": "Teacher FP32 (PyTorch)", "backend": "cpu-fp32", "size_mb": base_mb, "lat_b1_ms": base_lat_b1, "lat_b128_ms": base_lat_b128, "test_acc": base_acc},
        {"variant": "Teacher Dynamic INT8 (Linear)", "backend": backend, "size_mb": dyn_mb, "lat_b1_ms": dyn_lat_b1, "lat_b128_ms": dyn_lat_b128, "test_acc": dyn_acc},
        {"variant": "Teacher Static INT8 (Conv+Linear)", "backend": backend, "size_mb": stat_mb, "lat_b1_ms": stat_lat_b1, "lat_b128_ms": stat_lat_b128, "test_acc": stat_acc},
        {"variant": "Teacher FP32 (ONNX Runtime)", "backend": "onnxruntime-cpu", "size_mb": ort_mb, "lat_b1_ms": ort_lat_b1, "lat_b128_ms": ort_lat_b128, "test_acc": ort_acc},
    ])
    df.to_csv(results_dir / "quant_onnx_results.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
