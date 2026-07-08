from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


def load_config(path: str | os.PathLike[str] = "configs/default.yaml") -> dict[str, Any]:
    """Load a YAML configuration file."""
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def deep_get(config: dict[str, Any], dotted_key: str, default: Any = None) -> Any:
    """Read nested config values with a dotted key such as models.detector.backend."""
    current: Any = config
    for part in dotted_key.split("."):
        if not isinstance(current, dict) or part not in current:
            return default
        current = current[part]
    return current


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def get_device(preferred: str = "cuda", require_gpu: bool = False) -> torch.device:
    preferred = str(preferred).lower()
    if preferred.startswith("cuda"):
        if torch.cuda.is_available():
            return torch.device(preferred)
        if require_gpu:
            raise RuntimeError(
                "CUDA GPU was requested but torch.cuda.is_available() is false. "
                "Install a CUDA-enabled PyTorch/TorchVision build or set project.require_gpu=false."
            )
    return torch.device("cpu")


def device_summary(device: torch.device) -> str:
    if device.type == "cuda":
        index = device.index if device.index is not None else torch.cuda.current_device()
        return f"{device} ({torch.cuda.get_device_name(index)})"
    return "cpu"


def assert_torchvision_cuda_ops() -> None:
    """Fail early when TorchVision was installed without CUDA custom ops."""
    if not torch.cuda.is_available():
        return
    try:
        from torchvision.ops import nms

        boxes = torch.tensor([[0.0, 0.0, 1.0, 1.0]], device="cuda")
        scores = torch.tensor([1.0], device="cuda")
        nms(boxes, scores, 0.5)
    except Exception as exc:
        raise RuntimeError(
            "TorchVision CUDA ops are unavailable. Faster R-CNN uses torchvision.ops "
            "and cannot run fully on GPU with this install. Use the YOLO backend now, "
            "or reinstall Torch/TorchVision with matching CUDA builds."
        ) from exc


def resolve_path(path: str | os.PathLike[str]) -> Path:
    return Path(path).expanduser().resolve()
