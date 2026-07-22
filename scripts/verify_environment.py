from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torchvision

from utils.config import assert_torchvision_cuda_ops


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. This project is configured to require an NVIDIA GPU. "
            "Install the CUDA 12.4 requirements in an isolated virtual environment."
        )

    assert_torchvision_cuda_ops()
    device = torch.device("cuda")
    probe = torch.randn(32, 32, device=device)
    _ = probe @ probe
    print("Environment ready")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"PyTorch: {torch.__version__}")
    print(f"TorchVision: {torchvision.__version__}")
    print("TorchVision CUDA ops: ready")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Environment check failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
