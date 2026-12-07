import importlib.metadata
import platform
import sys
from pathlib import Path

import pandas as pd
import torch


def log_versions(results_dir: Path) -> None:
    packages = ["numpy", "pandas", "matplotlib", "torch", "torchvision", "onnx", "onnxruntime"]
    lines = [f"Python: {sys.version.split()[0]} ({platform.platform()})", "-" * 40]
    for pkg in packages:
        try:
            ver = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            ver = "NOT INSTALLED"
        lines.append(f"{pkg}=={ver}")
    (results_dir / "versions.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def symmetric_quant_dequant(w: torch.Tensor, bits: int, per_channel: bool = False) -> tuple[torch.Tensor, float]:
    qmax = (2 ** (bits - 1)) - 1
    qmin = -qmax

    if per_channel:
        flat = w.view(w.size(0), -1)
        max_abs = flat.abs().max(dim=1).values.clamp(min=1e-12)
        view_shape = [w.size(0)] + [1] * (w.ndim - 1)
        scale = (max_abs / qmax).view(*view_shape)
    else:
        max_abs = w.abs().max().clamp(min=1e-12)
        scale = max_abs / qmax

    q = torch.clamp(torch.round(w / scale), qmin, qmax)
    w_hat = q * scale
    mse = float(torch.mean((w - w_hat) ** 2))
    return w_hat, mse


def main() -> None:
    lab08_dir = Path(__file__).resolve().parents[1]
    results_dir = lab08_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    log_versions(results_dir)

    teacher_ckpt = lab08_dir.parent / "lab07" / "results" / "teacher_dense.pt"
    state = torch.load(teacher_ckpt, map_location="cpu", weights_only=True)
    w = state["conv2.weight"].float()

    rows = []
    for bits in [8, 4, 2]:
        _, mse_tensor = symmetric_quant_dequant(w, bits=bits, per_channel=False)
        _, mse_channel = symmetric_quant_dequant(w, bits=bits, per_channel=True)
        rows.append({
            "bits": f"{bits}-bit (qmax={(2**(bits-1))-1})",
            "per_tensor_mse": f"{mse_tensor:.6e}",
            "per_channel_mse": f"{mse_channel:.6e}",
            "mse_reduction_x": round(mse_tensor / mse_channel, 2),
        })

    df = pd.DataFrame(rows)
    df.to_csv(results_dir / "manual_quant_mse.csv", index=False)
    print(f"Tensor: conv2.weight | shape={tuple(w.shape)} | min={w.min():.4f} | max={w.max():.4f}\n")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
