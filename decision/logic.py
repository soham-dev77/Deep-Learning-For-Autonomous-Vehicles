from __future__ import annotations

from dataclasses import dataclass

from utils.labels import SIGN_ACTIONS
from utils.types import DecisionResult, Detection, LaneInfo, SignPrediction, Trajectory


@dataclass(slots=True)
class DecisionEngine:
    obstacle_labels: set[str]
    lane_center_tolerance_px: float = 35.0

    def decide(
        self,
        lane: LaneInfo,
        detections: list[Detection],
        signs: list[SignPrediction],
        trajectories: list[Trajectory],
    ) -> DecisionResult:
        reasons: list[str] = []
        lane_action = self._lane_action(lane)
        reasons.append(lane_action)

        alert = False
        risk_detections: list[Detection] = []
        for detection in detections:
            if detection.label.lower() in self.obstacle_labels:
                alert = True
                risk_detections.append(detection)
        if risk_detections:
            labels = sorted({item.label for item in risk_detections})
            reasons.append(f"obstacle ahead: {', '.join(labels)}")

        sign_action = None
        if signs:
            strongest = max(signs, key=lambda item: item.score)
            sign_action = strongest.action or SIGN_ACTIONS.get(strongest.label.lower())
            if sign_action:
                reasons.append(f"traffic sign: {strongest.label} -> {sign_action}")

        if sign_action == "STOP":
            action = "STOP"
            alert = True
        elif alert:
            action = "SLOW_DOWN_ALERT"
        else:
            action = lane_action

        return DecisionResult(
            action=action,
            lane_action=lane_action,
            alert=alert,
            reasons=reasons,
            metadata={
                "num_detections": len(detections),
                "num_signs": len(signs),
                "num_trajectories": len(trajectories),
            },
        )

    def _lane_action(self, lane: LaneInfo) -> str:
        if not lane.detected or lane.center_offset_px is None:
            return "LANE_UNKNOWN_KEEP_CAUTION"
        if abs(lane.center_offset_px) <= self.lane_center_tolerance_px:
            return "STAY_CENTERED"
        if lane.center_offset_px > 0:
            return "STEER_RIGHT_TO_CENTER"
        return "STEER_LEFT_TO_CENTER"

