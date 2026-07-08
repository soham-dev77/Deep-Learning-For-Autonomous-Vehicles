from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import torch

from decision.lane_geometry import classical_lane_mask, estimate_lane_center
from decision.logic import DecisionEngine
from models.traffic_sign_cnn import TrafficSignCNN
from models.trajectory_lstm import TrajectoryLSTM
from models.unet import UNet
from pipeline.tracker import CentroidTracker
from utils.io import ensure_dir
from utils.types import Detection, SignPrediction
from visualization.overlays import render_frame


def build_demo_frame() -> np.ndarray:
    frame = np.zeros((480, 854, 3), dtype=np.uint8)
    frame[:] = (40, 45, 45)
    cv2.rectangle(frame, (0, 260), (854, 480), (55, 55, 55), -1)
    cv2.line(frame, (320, 480), (410, 260), (255, 255, 255), 8)
    cv2.line(frame, (545, 480), (450, 260), (255, 255, 255), 8)
    cv2.rectangle(frame, (520, 250), (610, 390), (30, 30, 220), -1)
    cv2.circle(frame, (690, 180), 32, (0, 0, 255), -1)
    cv2.putText(frame, "STOP", (657, 188), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    return frame


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for this project smoke test.")
    device = torch.device("cuda")
    print(f"Using device: {device} ({torch.cuda.get_device_name(0)})")
    unet = UNet(base_channels=16).to(device).eval()
    sign_model = TrafficSignCNN(num_classes=43).to(device).eval()
    trajectory_model = TrajectoryLSTM(hidden_size=32, num_layers=1).to(device).eval()

    with torch.inference_mode():
        lane_logits = unet(torch.randn(1, 3, 128, 192, device=device))
        sign_logits = sign_model(torch.randn(2, 3, 64, 64, device=device))
        trajectory = trajectory_model(torch.randn(1, 8, 2, device=device), future_steps=12)
    print(
        "model smoke:",
        f"lane={tuple(lane_logits.shape)}",
        f"sign={tuple(sign_logits.shape)}",
        f"trajectory={tuple(trajectory.shape)}",
    )

    frame = build_demo_frame()
    lane = estimate_lane_center(classical_lane_mask(frame))
    detections = [Detection(bbox=(520, 250, 610, 390), score=0.96, label="person")]
    tracker = CentroidTracker()
    for step in range(10):
        detections[0].bbox = (520 + step * 3, 250, 610 + step * 3, 390)
        tracker.update(detections)
    signs = [SignPrediction(label="stop", score=0.99, bbox=(650, 140, 730, 220), action="STOP")]
    decision = DecisionEngine(obstacle_labels={"person", "car", "truck"}).decide(
        lane,
        detections,
        signs,
        [],
    )
    annotated = render_frame(frame, lane, detections, signs, [], decision)
    output_dir = ensure_dir("outputs/frames")
    output_path = Path(output_dir) / "smoke_test.jpg"
    cv2.imwrite(str(output_path), annotated)
    print(f"wrote {output_path.resolve()}")


if __name__ == "__main__":
    main()
