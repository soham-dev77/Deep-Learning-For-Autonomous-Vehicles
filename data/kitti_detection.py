from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset

from data.transforms import detection_image_to_tensor


KITTI_CLASSES = ["Car", "Van", "Truck", "Pedestrian", "Person_sitting", "Cyclist", "Tram", "Misc"]


def parse_kitti_label_file(path: str | Path) -> list[dict]:
    labels: list[dict] = []
    if not Path(path).exists():
        return labels
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.strip().split()
            if len(parts) < 15:
                continue
            object_type = parts[0]
            if object_type == "DontCare":
                continue
            labels.append(
                {
                    "type": object_type,
                    "truncated": float(parts[1]),
                    "occluded": int(parts[2]),
                    "alpha": float(parts[3]),
                    "bbox": [float(v) for v in parts[4:8]],
                    "dimensions": [float(v) for v in parts[8:11]],
                    "location": [float(v) for v in parts[11:14]],
                    "rotation_y": float(parts[14]),
                }
            )
    return labels


class KittiDetectionDataset(Dataset):
    """KITTI object detection adapter for Faster R-CNN style training."""

    def __init__(self, root: str | Path, split: str = "training") -> None:
        self.root = Path(root)
        base = self.root / "Kitti" / "raw" / split
        if not base.exists():
            base = self.root / split
        self.image_dir = base / "image_2"
        self.label_dir = base / "label_2"
        self.image_paths = sorted(self.image_dir.glob("*.png"))
        if not self.image_paths:
            raise FileNotFoundError(f"No KITTI PNG images found in {self.image_dir}")
        self.class_to_label = {name: idx + 1 for idx, name in enumerate(KITTI_CLASSES)}
        self.label_to_name = {idx: name for name, idx in self.class_to_label.items()}

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int):
        image_path = self.image_paths[index]
        image = Image.open(image_path).convert("RGB")
        label_path = self.label_dir / f"{image_path.stem}.txt"
        labels = parse_kitti_label_file(label_path)

        boxes: list[list[float]] = []
        class_ids: list[int] = []
        areas: list[float] = []
        for item in labels:
            class_id = self.class_to_label.get(item["type"])
            if class_id is None:
                continue
            x1, y1, x2, y2 = item["bbox"]
            if x2 <= x1 or y2 <= y1:
                continue
            boxes.append([x1, y1, x2, y2])
            class_ids.append(class_id)
            areas.append((x2 - x1) * (y2 - y1))

        target = {
            "boxes": torch.as_tensor(boxes, dtype=torch.float32),
            "labels": torch.as_tensor(class_ids, dtype=torch.int64),
            "image_id": torch.tensor([index], dtype=torch.int64),
            "area": torch.as_tensor(areas, dtype=torch.float32),
            "iscrowd": torch.zeros((len(boxes),), dtype=torch.int64),
        }
        return detection_image_to_tensor(image), target

