from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights, fasterrcnn_resnet50_fpn

from utils.config import assert_torchvision_cuda_ops
from utils.io import load_checkpoint
from utils.types import Detection


class YoloDetector:
    """Ultralytics YOLO wrapper returning project-native Detection objects."""

    def __init__(
        self,
        weights: str | Path = "yolov8n.pt",
        device: str = "cuda",
        confidence_threshold: float = 0.35,
        iou_threshold: float = 0.45,
    ) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError("Install ultralytics to use the YOLO detector.") from exc
        if str(device).startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("YOLO detector requires CUDA, but CUDA is not available.")
        self.model = YOLO(str(weights))
        self.device = 0 if str(device).startswith("cuda") else device
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold

    def predict(self, frame_bgr: np.ndarray) -> list[Detection]:
        results = self.model.predict(
            source=frame_bgr,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            device=self.device,
            verbose=False,
        )
        detections: list[Detection] = []
        if not results:
            return detections
        result = results[0]
        names = result.names
        for box in result.boxes:
            xyxy = box.xyxy[0].detach().cpu().tolist()
            score = float(box.conf[0].detach().cpu())
            class_id = int(box.cls[0].detach().cpu())
            detections.append(
                Detection(
                    bbox=tuple(float(v) for v in xyxy),
                    score=score,
                    label=str(names.get(class_id, class_id)),
                    class_id=class_id,
                )
            )
        return detections


class FasterRCNNDetector:
    """TorchVision Faster R-CNN wrapper for inference."""

    def __init__(
        self,
        checkpoint: str | Path | None = None,
        num_classes: int | None = None,
        label_names: dict[int, str] | None = None,
        device: str = "cuda",
        confidence_threshold: float = 0.35,
    ) -> None:
        if str(device).startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("Faster R-CNN detector requires CUDA, but CUDA is not available.")
        if str(device).startswith("cuda"):
            assert_torchvision_cuda_ops()
        self.device = torch.device(device)
        if checkpoint:
            state = load_checkpoint(checkpoint, map_location=self.device)
            checkpoint_num_classes = state.get("num_classes")
            if checkpoint_num_classes is None:
                classifier_weights = state["model_state"].get("roi_heads.box_predictor.cls_score.weight")
                if classifier_weights is None:
                    raise ValueError("Faster R-CNN checkpoint has no classifier shape metadata.")
                checkpoint_num_classes = int(classifier_weights.shape[0])
            expected_num_classes = int(num_classes or checkpoint_num_classes)
            model = fasterrcnn_resnet50_fpn(
                weights=None,
                weights_backbone=None,
                num_classes=expected_num_classes,
            )
            model.load_state_dict(state["model_state"])
            saved_labels = state.get("label_to_name", {})
            self.label_names = {
                int(class_id): str(name) for class_id, name in saved_labels.items()
            } if saved_labels else (label_names or {})
        else:
            weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
            model = fasterrcnn_resnet50_fpn(weights=weights)
            self.label_names = {idx: name for idx, name in enumerate(weights.meta["categories"])}
        self.model = model.to(self.device).eval()
        self.confidence_threshold = confidence_threshold

    @torch.inference_mode()
    def predict(self, frame_bgr: np.ndarray) -> list[Detection]:
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(frame_rgb).permute(2, 0, 1).float().div(255.0).to(self.device)
        output = self.model([tensor])[0]
        detections: list[Detection] = []
        for box, score, label in zip(output["boxes"], output["scores"], output["labels"]):
            score_value = float(score.detach().cpu())
            if score_value < self.confidence_threshold:
                continue
            class_id = int(label.detach().cpu())
            detections.append(
                Detection(
                    bbox=tuple(float(v) for v in box.detach().cpu().tolist()),
                    score=score_value,
                    label=str(self.label_names.get(class_id, class_id)),
                    class_id=class_id,
                )
            )
        return detections


def build_detector(config: dict, device: str) -> YoloDetector | FasterRCNNDetector:
    backend = config.get("backend", "yolo").lower()
    if backend == "yolo":
        return YoloDetector(
            weights=config.get("yolo_weights", "yolov8n.pt"),
            device=device,
            confidence_threshold=float(config.get("confidence_threshold", 0.35)),
            iou_threshold=float(config.get("iou_threshold", 0.45)),
        )
    if backend == "fasterrcnn":
        checkpoint = config.get("fasterrcnn_checkpoint")
        checkpoint_path = Path(checkpoint) if checkpoint else None
        if checkpoint_path and not checkpoint_path.exists():
            checkpoint_path = None
        return FasterRCNNDetector(
            checkpoint=checkpoint_path,
            device=device,
            confidence_threshold=float(config.get("confidence_threshold", 0.35)),
        )
    raise ValueError(f"Unsupported detector backend: {backend}")
