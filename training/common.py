from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import torch
from torch import nn

from utils.io import ensure_dir


def build_optimizer(
    parameters: Iterable[torch.nn.Parameter],
    learning_rate: float,
    weight_decay: float = 1e-4,
) -> torch.optim.Optimizer:
    return torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=weight_decay)


def save_best_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metric_name: str,
    metric_value: float,
    path: str | Path,
    metadata: dict[str, Any] | None = None,
) -> None:
    ensure_dir(Path(path).parent)
    checkpoint: dict[str, Any] = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "metric_name": metric_name,
        "metric_value": metric_value,
    }
    if metadata:
        checkpoint.update(metadata)
    torch.save(checkpoint, path)


class AverageMeter:
    def __init__(self) -> None:
        self.total = 0.0
        self.count = 0

    def update(self, value: float, n: int = 1) -> None:
        self.total += value * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.total / max(1, self.count)
