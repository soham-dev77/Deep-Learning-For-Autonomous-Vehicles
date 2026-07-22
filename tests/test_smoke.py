from __future__ import annotations

import numpy as np
import torch

from decision.lane_geometry import estimate_lane_center
from decision.logic import DecisionEngine
from models import object_detector as detector_module
from models.object_detector import FasterRCNNDetector
from models.trajectory_lstm import TrajectoryLSTM
from models.unet import UNet
from utils.types import Detection, LaneInfo, SignPrediction
from visualization.overlays import render_frame


def test_unet_forward_shape() -> None:
    model = UNet(base_channels=8)
    x = torch.randn(2, 3, 64, 96)
    y = model(x)
    assert y.shape == (2, 1, 64, 96)


def test_trajectory_forward_shape() -> None:
    model = TrajectoryLSTM(hidden_size=16, num_layers=1)
    observed = torch.randn(4, 8, 2)
    pred = model(observed, future_steps=12)
    assert pred.shape == (4, 12, 2)


def test_decision_stop_alert() -> None:
    lane = LaneInfo(True, None, 0.0, 0.9, "lane detected")
    detections = [Detection((10, 10, 50, 90), 0.9, "person")]
    signs = [SignPrediction("stop", 0.99, (100, 20, 140, 60), "STOP")]
    result = DecisionEngine(obstacle_labels={"person"}).decide(lane, detections, signs, [])
    assert result.action == "STOP"
    assert result.alert


def test_lane_center_and_render() -> None:
    frame = np.zeros((120, 200, 3), dtype=np.uint8)
    mask = np.zeros((120, 200), dtype=np.uint8)
    mask[70:, 70:75] = 255
    mask[70:, 125:130] = 255
    lane = estimate_lane_center(mask, min_pixels=10)
    decision = DecisionEngine(obstacle_labels={"person"}).decide(lane, [], [], [])
    rendered = render_frame(frame, lane, [], [], [], decision)
    assert lane.detected
    assert rendered.shape == frame.shape


def test_fasterrcnn_checkpoint_restores_label_mapping(tmp_path, monkeypatch) -> None:
    class DummyDetectorModel:
        def load_state_dict(self, state):
            self.state = state

        def to(self, device):
            return self

        def eval(self):
            return self

    captured: dict[str, object] = {}

    def build_dummy_model(**kwargs):
        captured.update(kwargs)
        return DummyDetectorModel()

    monkeypatch.setattr(detector_module, "fasterrcnn_resnet50_fpn", build_dummy_model)
    checkpoint = tmp_path / "detector.pt"
    torch.save(
        {
            "model_state": {"roi_heads.box_predictor.cls_score.weight": torch.zeros(3, 4)},
            "num_classes": 3,
            "label_to_name": {1: "person", 2: "car"},
        },
        checkpoint,
    )

    detector = FasterRCNNDetector(checkpoint=checkpoint, device="cpu")
    assert captured["num_classes"] == 3
    assert detector.label_names == {1: "person", 2: "car"}
