from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from data.transforms import IMAGENET_MEAN, IMAGENET_STD, image_classifier_transforms
from decision.lane_geometry import classical_lane_mask, estimate_lane_center
from models.traffic_sign_cnn import build_sign_model
from models.trajectory_lstm import TrajectoryLSTM, constant_velocity_forecast
from models.unet import UNet
from utils.io import load_checkpoint
from utils.labels import GTSRB_CLASSES, SIGN_ACTIONS
from utils.types import Detection, LaneInfo, SignPrediction, Trajectory


class LaneSegmenter:
    def __init__(
        self,
        checkpoint: str | Path | None,
        image_size: tuple[int, int] = (288, 512),
        threshold: float = 0.5,
        device: str = "cuda",
        use_classical_fallback: bool = True,
    ) -> None:
        if str(device).startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("LaneSegmenter requires CUDA, but CUDA is not available.")
        self.device = torch.device(device)
        self.image_size = image_size
        self.threshold = threshold
        self.use_classical_fallback = use_classical_fallback
        self.model: UNet | None = None
        checkpoint_path = Path(checkpoint) if checkpoint else None
        if checkpoint_path and checkpoint_path.exists():
            model = UNet(base_channels=32).to(self.device)
            state = load_checkpoint(checkpoint_path, self.device)
            model.load_state_dict(state["model_state"])
            model.eval()
            self.model = model

    @torch.inference_mode()
    def predict(self, frame_bgr: np.ndarray) -> LaneInfo:
        if self.model is None:
            if not self.use_classical_fallback:
                return LaneInfo(False, None, None, 0.0, "lane checkpoint missing")
            mask = classical_lane_mask(frame_bgr)
            lane = estimate_lane_center(mask)
            lane.message = "lane fallback" if lane.detected else lane.message
            return lane

        height, width = self.image_size
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        resized = (resized - np.array(IMAGENET_MEAN, dtype=np.float32)) / np.array(
            IMAGENET_STD, dtype=np.float32
        )
        tensor = torch.from_numpy(resized.transpose(2, 0, 1)).unsqueeze(0).float().to(self.device)
        prob = torch.sigmoid(self.model(tensor))[0, 0].detach().cpu().numpy()
        mask = (prob >= self.threshold).astype(np.uint8) * 255
        mask = cv2.resize(mask, (frame_bgr.shape[1], frame_bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
        lane = estimate_lane_center(mask)
        lane.message = "U-Net lane" if lane.detected else lane.message
        lane.confidence = float(prob.mean())
        return lane


class TrafficSignRecognizer:
    def __init__(
        self,
        checkpoint: str | Path | None,
        architecture: str = "resnet18",
        image_size: tuple[int, int] = (64, 64),
        confidence_threshold: float = 0.75,
        device: str = "cuda",
        use_color_candidates: bool = True,
    ) -> None:
        if str(device).startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("TrafficSignRecognizer requires CUDA, but CUDA is not available.")
        self.device = torch.device(device)
        self.confidence_threshold = confidence_threshold
        self.use_color_candidates = use_color_candidates
        self.transform = image_classifier_transforms(image_size=image_size, train=False)
        self.model = None
        checkpoint_path = Path(checkpoint) if checkpoint else None
        if checkpoint_path and checkpoint_path.exists():
            model = build_sign_model(architecture=architecture, num_classes=43, pretrained=False)
            state = load_checkpoint(checkpoint_path, self.device)
            model.load_state_dict(state["model_state"])
            model.to(self.device).eval()
            self.model = model

    @torch.inference_mode()
    def predict(self, frame_bgr: np.ndarray) -> list[SignPrediction]:
        if self.model is None or not self.use_color_candidates:
            return []
        candidates = find_sign_candidates(frame_bgr)
        signs: list[SignPrediction] = []
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        for x1, y1, x2, y2 in candidates:
            crop = frame_rgb[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            tensor = self.transform(Image.fromarray(crop)).unsqueeze(0).to(self.device)
            probs = torch.softmax(self.model(tensor), dim=1)[0]
            score, class_id = torch.max(probs, dim=0)
            score_value = float(score.detach().cpu())
            if score_value < self.confidence_threshold:
                continue
            label = GTSRB_CLASSES[int(class_id)]
            signs.append(
                SignPrediction(
                    label=label,
                    score=score_value,
                    bbox=(float(x1), float(y1), float(x2), float(y2)),
                    action=SIGN_ACTIONS.get(label),
                )
            )
        return signs


def find_sign_candidates(frame_bgr: np.ndarray, min_area: int = 250) -> list[tuple[int, int, int, int]]:
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    red1 = cv2.inRange(hsv, (0, 70, 60), (12, 255, 255))
    red2 = cv2.inRange(hsv, (165, 70, 60), (180, 255, 255))
    blue = cv2.inRange(hsv, (90, 60, 60), (135, 255, 255))
    mask = cv2.bitwise_or(cv2.bitwise_or(red1, red2), blue)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    height, width = frame_bgr.shape[:2]
    boxes: list[tuple[int, int, int, int]] = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        aspect = w / max(1, h)
        if not 0.45 <= aspect <= 1.7:
            continue
        pad = int(max(w, h) * 0.25)
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(width, x + w + pad)
        y2 = min(height, y + h + pad)
        boxes.append((x1, y1, x2, y2))
    return boxes


class TrajectoryPredictor:
    def __init__(
        self,
        checkpoint: str | Path | None,
        sequence_length: int = 8,
        prediction_length: int = 12,
        hidden_size: int = 128,
        num_layers: int = 2,
        device: str = "cuda",
    ) -> None:
        if str(device).startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("TrajectoryPredictor requires CUDA, but CUDA is not available.")
        self.device = torch.device(device)
        self.sequence_length = sequence_length
        self.prediction_length = prediction_length
        self.model: TrajectoryLSTM | None = None
        checkpoint_path = Path(checkpoint) if checkpoint else None
        if checkpoint_path and checkpoint_path.exists():
            model = TrajectoryLSTM(hidden_size=hidden_size, num_layers=num_layers).to(self.device)
            state = load_checkpoint(checkpoint_path, self.device)
            model.load_state_dict(state["model_state"])
            model.eval()
            self.model = model

    @torch.inference_mode()
    def predict(
        self,
        histories: dict[int, list[tuple[float, float]]],
        labels: dict[int, str],
    ) -> list[Trajectory]:
        trajectories: list[Trajectory] = []
        for track_id, history in histories.items():
            if len(history) < 2:
                continue
            observed = history[-self.sequence_length :]
            if self.model is not None and len(observed) >= self.sequence_length:
                tensor = torch.tensor(observed, dtype=torch.float32, device=self.device).unsqueeze(0)
                pred = self.model(tensor, future_steps=self.prediction_length)[0].detach().cpu().tolist()
                predicted = [(float(x), float(y)) for x, y in pred]
            else:
                predicted = constant_velocity_forecast(observed, self.prediction_length)
            trajectories.append(
                Trajectory(
                    track_id=track_id,
                    label=labels.get(track_id, "object"),
                    observed=list(observed),
                    predicted=predicted,
                )
            )
        return trajectories
