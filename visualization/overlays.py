from __future__ import annotations

import cv2
import numpy as np

from utils.types import DecisionResult, Detection, LaneInfo, SignPrediction, Trajectory


LANE_COLOR = (40, 220, 40)
BOX_COLOR = (30, 180, 255)
SIGN_COLOR = (255, 180, 30)
TRAJECTORY_COLOR = (255, 80, 160)
TEXT_BG = (20, 20, 20)


def draw_lane_overlay(frame: np.ndarray, lane: LaneInfo, alpha: float = 0.35) -> np.ndarray:
    if lane.mask is None:
        return frame
    mask = lane.mask
    if mask.shape[:2] != frame.shape[:2]:
        mask = cv2.resize(mask, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)
    overlay = frame.copy()
    overlay[mask > 0] = LANE_COLOR
    return cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0)


def draw_detections(frame: np.ndarray, detections: list[Detection]) -> np.ndarray:
    for detection in detections:
        x1, y1, x2, y2 = [int(v) for v in detection.bbox]
        color = (40, 80, 255) if detection.label.lower() in {"person", "pedestrian"} else BOX_COLOR
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"{detection.label} {detection.score:.2f}"
        if detection.track_id is not None:
            label = f"#{detection.track_id} {label}"
        _label_box(frame, label, (x1, max(0, y1 - 8)), color)
    return frame


def draw_signs(frame: np.ndarray, signs: list[SignPrediction]) -> np.ndarray:
    for sign in signs:
        x1, y1, x2, y2 = [int(v) for v in sign.bbox]
        cv2.rectangle(frame, (x1, y1), (x2, y2), SIGN_COLOR, 2)
        text = f"{sign.label} {sign.score:.2f}"
        if sign.action:
            text += f" -> {sign.action}"
        _label_box(frame, text, (x1, max(0, y1 - 8)), SIGN_COLOR)
    return frame


def draw_trajectories(frame: np.ndarray, trajectories: list[Trajectory]) -> np.ndarray:
    for trajectory in trajectories:
        if len(trajectory.observed) >= 2:
            obs_points = np.array(trajectory.observed, dtype=np.int32)
            cv2.polylines(frame, [obs_points], False, (200, 200, 200), 2)
        if len(trajectory.predicted) >= 2:
            pred_points = np.array(trajectory.predicted, dtype=np.int32)
            cv2.polylines(frame, [pred_points], False, TRAJECTORY_COLOR, 2)
            for point in pred_points[:: max(1, len(pred_points) // 4)]:
                cv2.circle(frame, tuple(point), 3, TRAJECTORY_COLOR, -1)
    return frame


def draw_decision_panel(frame: np.ndarray, decision: DecisionResult, lane: LaneInfo) -> np.ndarray:
    lines = [
        f"Decision: {decision.action}",
        f"Lane: {lane.message} offset={lane.center_offset_px:.1f}px"
        if lane.center_offset_px is not None
        else f"Lane: {lane.message}",
    ]
    lines.extend(decision.reasons[:3])
    x, y = 16, 24
    width = 520
    height = 28 * len(lines) + 12
    cv2.rectangle(frame, (x - 8, y - 22), (x + width, y - 22 + height), TEXT_BG, -1)
    cv2.rectangle(frame, (x - 8, y - 22), (x + width, y - 22 + height), (80, 80, 80), 1)
    for idx, line in enumerate(lines):
        color = (80, 80, 255) if idx == 0 and "STOP" in decision.action else (245, 245, 245)
        cv2.putText(
            frame,
            line,
            (x, y + idx * 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
            cv2.LINE_AA,
        )
    return frame


def render_frame(
    frame: np.ndarray,
    lane: LaneInfo,
    detections: list[Detection],
    signs: list[SignPrediction],
    trajectories: list[Trajectory],
    decision: DecisionResult,
) -> np.ndarray:
    output = draw_lane_overlay(frame.copy(), lane)
    output = draw_detections(output, detections)
    output = draw_signs(output, signs)
    output = draw_trajectories(output, trajectories)
    output = draw_decision_panel(output, decision, lane)
    return output


def _label_box(frame: np.ndarray, text: str, origin: tuple[int, int], color: tuple[int, int, int]) -> None:
    x, y = origin
    (width, height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(frame, (x, y - height - baseline - 4), (x + width + 8, y + 4), color, -1)
    cv2.putText(
        frame,
        text,
        (x + 4, y - 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (10, 10, 10),
        1,
        cv2.LINE_AA,
    )

