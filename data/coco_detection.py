from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset

from data.transforms import detection_image_to_tensor


class CocoDetectionDataset(Dataset):
    """Minimal COCO detection dataset that returns Faster R-CNN compatible targets."""

    def __init__(
        self,
        image_root: str | Path,
        annotation_file: str | Path,
        keep_categories: list[str] | None = None,
    ) -> None:
        self.image_root = Path(image_root)
        with Path(annotation_file).open("r", encoding="utf-8") as handle:
            payload = json.load(handle)

        categories = {item["id"]: item["name"] for item in payload["categories"]}
        if keep_categories:
            keep = {name.lower() for name in keep_categories}
            category_ids = [cid for cid, name in categories.items() if name.lower() in keep]
        else:
            category_ids = sorted(categories)

        self.category_to_label = {cid: idx + 1 for idx, cid in enumerate(sorted(category_ids))}
        self.label_to_name = {idx: categories[cid] for cid, idx in self.category_to_label.items()}
        self.images = {item["id"]: item for item in payload["images"]}
        grouped: dict[int, list[dict]] = defaultdict(list)
        for ann in payload["annotations"]:
            if ann.get("iscrowd", 0):
                continue
            if ann["category_id"] not in self.category_to_label:
                continue
            grouped[ann["image_id"]].append(ann)

        self.ids = [image_id for image_id in sorted(self.images) if grouped.get(image_id)]
        self.annotations = grouped

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int):
        image_id = self.ids[index]
        image_meta = self.images[image_id]
        image_path = self.image_root / image_meta["file_name"]
        image = Image.open(image_path).convert("RGB")

        boxes: list[list[float]] = []
        labels: list[int] = []
        areas: list[float] = []
        for ann in self.annotations[image_id]:
            x, y, w, h = ann["bbox"]
            if w <= 1 or h <= 1:
                continue
            boxes.append([x, y, x + w, y + h])
            labels.append(self.category_to_label[ann["category_id"]])
            areas.append(float(ann.get("area", w * h)))

        target = {
            "boxes": torch.as_tensor(boxes, dtype=torch.float32),
            "labels": torch.as_tensor(labels, dtype=torch.int64),
            "image_id": torch.tensor([image_id], dtype=torch.int64),
            "area": torch.as_tensor(areas, dtype=torch.float32),
            "iscrowd": torch.zeros((len(boxes),), dtype=torch.int64),
        }
        return detection_image_to_tensor(image), target


def detection_collate(batch):
    images, targets = zip(*batch)
    return list(images), list(targets)

