import copy
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn
import torch.ao.quantization as tq

LAB07_SRC = Path(__file__).resolve().parents[2] / "lab07" / "src"
sys.path.insert(0, str(LAB07_SRC))
from models_data import StudentCNN, TeacherCNN, eval_accuracy, get_loaders, measure_cpu_latency_ms, set_seeds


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


def fuse_sequential_blocks(module: nn.Module) -> None:
    for name, child in module.named_children():
        if isinstance(child, nn.Sequential):
            layers = list(child.named_children())
            pairs = []
            i = 0
            while i < len(layers) - 1:
                n1, m1 = layers[i]
                n2, m2 = layers[i + 1]
                if isinstance(m1, (nn.Conv2d, nn.Linear)) and isinstance(m2, nn.ReLU):
                    pairs.append([n1, n2])
                    i += 2
                else:
                    i += 1
            if pairs:
                tq.fuse_modules(child, pairs, inplace=True)
        else:
            fuse_sequential_blocks(child)


def static_quantize(base: nn.Module, train_loader, backend: str) -> nn.Module:
    if hasattr(base, "conv1"):
        qmodel = QuantizableTeacherCNN(base).eval()
        tq.fuse_modules(
            qmodel,
            [["conv1", "relu1"], ["conv2", "relu2"], ["conv3", "relu3"], ["fc1", "relu4"]],
            inplace=True,
        )
    else:
        qmodel = tq.QuantWrapper(copy.deepcopy(base)).eval()
        fuse_sequential_blocks(qmodel.module)

    qmodel.qconfig = tq.get_default_qconfig(backend)
    tq.prepare(qmodel, inplace=True)
    seen = 0
    with torch.no_grad():
        for xb, _ in train_loader:
            qmodel(xb)
            seen += xb.size(0)
            if seen >= 500:
                break
    tq.convert(qmodel, inplace=True)
    return qmodel


def size_mb(model: nn.Module, path: Path) -> float:
    torch.save(model.state_dict(), path)
    return round(path.stat().st_size / (1024 ** 2), 4)


def main() -> None:
    set_seeds(42)
    lab08_dir = Path(__file__).resolve().parents[1]
    results_dir = lab08_dir / "results"
    lab07_res = lab08_dir.parent / "lab07" / "results"

    backend = "fbgemm" if "fbgemm" in torch.backends.quantized.supported_engines else "qnnpack"
    torch.backends.quantized.engine = backend

    train_loader, _, test_loader = get_loaders(batch_size=128, num_workers=0, seed=42)
    cpu = torch.device("cpu")

    teacher = TeacherCNN()
    teacher.load_state_dict(torch.load(lab07_res / "teacher_dense.pt", map_location="cpu", weights_only=True))
    teacher.eval()

    pruned50 = TeacherCNN(c1=16, c2=32, c3=64, fc_dim=72)
    pruned50.load_state_dict(torch.load(lab07_res / "teacher_struct50.pt", map_location="cpu", weights_only=True))
    pruned50.eval()

    distilled = StudentCNN()
    distilled.load_state_dict(torch.load(lab07_res / "student_distilled.pt", map_location="cpu", weights_only=True))
    distilled.eval()

    dyn_teacher = tq.quantize_dynamic(copy.deepcopy(teacher), {nn.Linear}, dtype=torch.qint8)
    stat_teacher = static_quantize(teacher, train_loader, backend)
    pruned_quant = static_quantize(pruned50, train_loader, backend)
    distilled_quant = static_quantize(distilled, train_loader, backend)

    variants = [
        ("1. Baseline Teacher (FP32)", teacher, results_dir / "v1_baseline.pt"),
        ("2. Pruned 50% Struct (FP32)", pruned50, results_dir / "v2_pruned50.pt"),
        ("3. Distilled Student (FP32)", distilled, results_dir / "v3_distilled.pt"),
        ("4. Dynamic Quant (INT8 Lin)", dyn_teacher, results_dir / "v4_dyn_quant.pt"),
        ("5. Static Quant (INT8 Full)", stat_teacher, results_dir / "v5_stat_quant.pt"),
        ("6. Pruned 50% + Static INT8", pruned_quant, results_dir / "v6_pruned_quant.pt"),
        ("7. Distilled + Static INT8", distilled_quant, results_dir / "v7_distilled_quant.pt"),
    ]

    rows = []
    for name, mod, ckpt in variants:
        acc = eval_accuracy(mod, test_loader, cpu)
        mb = size_mb(mod, ckpt)
        lat_b1 = measure_cpu_latency_ms(mod, batch_size=1, runs=100)
        lat_b128 = measure_cpu_latency_ms(mod, batch_size=128, runs=20)
        rows.append({
            "variant": name,
            "size_mb": mb,
            "lat_b1_ms": lat_b1,
            "lat_b128_ms": lat_b128,
            "test_acc": acc,
        })

    df = pd.DataFrame(rows)
    df.to_csv(results_dir / "variant_comparison.csv", index=False)
    print(df.to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    labels = ["Baseline", "Pruned50", "Distilled", "DynQuant", "StatQuant", "Pruned+Q", "Distill+Q"]

    axes[0].scatter(df["lat_b128_ms"], df["test_acc"] * 100, s=90, color="#1f77b4")
    for i, txt in enumerate(labels):
        axes[0].annotate(txt, (df["lat_b128_ms"].iloc[i], df["test_acc"].iloc[i] * 100), xytext=(5, 4), textcoords="offset points", fontsize=8.5)
    axes[0].set_title("Test Accuracy vs. CPU Batch-128 Latency")
    axes[0].set_xlabel("Median Latency B=128 (ms)")
    axes[0].set_ylabel("Test Accuracy (%)")
    axes[0].grid(True, alpha=0.3)

    axes[1].scatter(df["size_mb"], df["test_acc"] * 100, s=90, color="#2ca02c")
    for i, txt in enumerate(labels):
        axes[1].annotate(txt, (df["size_mb"].iloc[i], df["test_acc"].iloc[i] * 100), xytext=(5, 4), textcoords="offset points", fontsize=8.5)
    axes[1].set_title("Test Accuracy vs. Model Disk Size")
    axes[1].set_xlabel("Artifact Size (MB)")
    axes[1].set_ylabel("Test Accuracy (%)")
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(results_dir / "quant_tradeoff.png", dpi=150)


if __name__ == "__main__":
    main()
