from __future__ import annotations

import torch


def binary_iou(logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5, eps: float = 1e-6) -> float:
    preds = (torch.sigmoid(logits) >= threshold).float()
    targets = (targets >= threshold).float()
    intersection = (preds * targets).sum(dim=(1, 2, 3))
    union = ((preds + targets) > 0).float().sum(dim=(1, 2, 3))
    iou = (intersection + eps) / (union + eps)
    return float(iou.mean().detach().cpu())


def dice_score_from_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
    eps: float = 1e-6,
) -> float:
    preds = (torch.sigmoid(logits) >= threshold).float()
    targets = (targets >= threshold).float()
    intersection = (preds * targets).sum(dim=(1, 2, 3))
    denominator = preds.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
    dice = (2.0 * intersection + eps) / (denominator + eps)
    return float(dice.mean().detach().cpu())


def classification_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    return float((preds == labels).float().mean().detach().cpu())


def center_ade(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Average displacement error for trajectory centers."""
    return float(torch.linalg.vector_norm(pred - target, dim=-1).mean().detach().cpu())


def bbox_iou(box_a: torch.Tensor, box_b: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Pairwise IoU for boxes in xyxy format."""
    top_left = torch.maximum(box_a[:, None, :2], box_b[None, :, :2])
    bottom_right = torch.minimum(box_a[:, None, 2:], box_b[None, :, 2:])
    wh = (bottom_right - top_left).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    area_a = (box_a[:, 2] - box_a[:, 0]).clamp(min=0) * (box_a[:, 3] - box_a[:, 1]).clamp(min=0)
    area_b = (box_b[:, 2] - box_b[:, 0]).clamp(min=0) * (box_b[:, 3] - box_b[:, 1]).clamp(min=0)
    return inter / (area_a[:, None] + area_b[None, :] - inter + eps)

