from __future__ import annotations

import glob
import json
from pathlib import Path

import cv2
import numpy as np
from torch.utils.data import Dataset

from data.transforms import SegmentationResizeNormalize


def iter_tusimple_labels(root: str | Path, labels_glob: str = "label_data*.json") -> list[dict]:
    """Read TuSimple line-delimited JSON labels."""
    root_path = Path(root)
    label_files = sorted(glob.glob(str(root_path / labels_glob)))
    samples: list[dict] = []
    for label_file in label_files:
        with Path(label_file).open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    samples.append(json.loads(line))
    return samples


def draw_tusimple_lane_mask(
    lanes: list[list[int]],
    h_samples: list[int],
    image_shape: tuple[int, int],
    lane_width_px: int = 8,
) -> np.ndarray:
    """Convert TuSimple lane polylines to a binary segmentation mask."""
    height, width = image_shape
    mask = np.zeros((height, width), dtype=np.uint8)
    for lane in lanes:
        points = [(int(x), int(y)) for x, y in zip(lane, h_samples) if int(x) >= 0]
        if len(points) < 2:
            continue
        cv2.polylines(mask, [np.array(points, dtype=np.int32)], False, 255, lane_width_px)
    return mask


class TuSimpleLaneDataset(Dataset):
    """TuSimple lane annotations adapted for U-Net semantic segmentation."""

    def __init__(
        self,
        root: str | Path,
        labels_glob: str = "label_data*.json",
        image_size: tuple[int, int] = (288, 512),
        lane_width_px: int = 8,
    ) -> None:
        self.root = Path(root)
        self.samples = iter_tusimple_labels(self.root, labels_glob)
        if not self.samples:
            raise FileNotFoundError(
                f"No TuSimple label files matched {self.root / labels_glob}. "
                "Download/extract TuSimple and keep label_data*.json at the dataset root."
            )
        self.lane_width_px = lane_width_px
        self.transform = SegmentationResizeNormalize(image_size=image_size)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        image_path = self.root / sample["raw_file"]
        image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise FileNotFoundError(f"Could not read TuSimple image: {image_path}")
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        mask = draw_tusimple_lane_mask(
            sample["lanes"],
            sample["h_samples"],
            image_shape=image_rgb.shape[:2],
            lane_width_px=self.lane_width_px,
        )
        image_tensor, mask_tensor = self.transform(image_rgb, mask)
        return {
            "image": image_tensor,
            "mask": mask_tensor,
            "path": str(image_path),
        }

