from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(slots=True)
class Detection:
    bbox: tuple[float, float, float, float]
    score: float
    label: str
    class_id: int | None = None
    track_id: int | None = None

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return (0.5 * (x1 + x2), 0.5 * (y1 + y2))


@dataclass(slots=True)
class LaneInfo:
    detected: bool
    mask: np.ndarray | None
    center_offset_px: float | None
    confidence: float
    message: str = ""


@dataclass(slots=True)
class SignPrediction:
    label: str
    score: float
    bbox: tuple[float, float, float, float]
    action: str | None = None


@dataclass(slots=True)
class Trajectory:
    track_id: int
    label: str
    observed: list[tuple[float, float]] = field(default_factory=list)
    predicted: list[tuple[float, float]] = field(default_factory=list)


@dataclass(slots=True)
class DecisionResult:
    action: str
    lane_action: str
    alert: bool
    reasons: list[str]
    metadata: dict[str, Any] = field(default_factory=dict)

