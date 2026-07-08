from __future__ import annotations

from pathlib import Path

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

from data.transforms import image_classifier_transforms
from utils.labels import GTSRB_CLASSES


IMAGE_SUFFIXES = {".ppm", ".png", ".jpg", ".jpeg"}


def discover_gtsrb_samples(root: str | Path, csv_path: str | Path | None = None) -> list[tuple[Path, int]]:
    """Support both the official per-class CSV layout and the common Train.csv layout."""
    root_path = Path(root)
    if csv_path is not None and Path(csv_path).exists():
        return _read_gtsrb_csv(root_path, Path(csv_path))

    for candidate in [root_path / "Train.csv", root_path / "train.csv", root_path / "GTSRB.csv"]:
        if candidate.exists():
            return _read_gtsrb_csv(root_path, candidate)

    samples: list[tuple[Path, int]] = []
    train_root = root_path / "Train" if (root_path / "Train").exists() else root_path
    for class_dir in sorted(p for p in train_root.iterdir() if p.is_dir()):
        if not class_dir.name.isdigit():
            continue
        label = int(class_dir.name)
        for image_path in sorted(class_dir.rglob("*")):
            if image_path.suffix.lower() in IMAGE_SUFFIXES:
                samples.append((image_path, label))
    return samples


def _read_gtsrb_csv(root: Path, csv_path: Path) -> list[tuple[Path, int]]:
    frame = pd.read_csv(csv_path, sep=None, engine="python")
    path_column = "Path" if "Path" in frame.columns else "Filename"
    label_column = "ClassId" if "ClassId" in frame.columns else "ClassID"
    samples: list[tuple[Path, int]] = []
    for _, row in frame.iterrows():
        image_path = Path(str(row[path_column]))
        if not image_path.is_absolute():
            image_path = root / image_path
        samples.append((image_path, int(row[label_column])))
    return samples


class GTSRBDataset(Dataset):
    """GTSRB traffic sign classification dataset."""

    def __init__(
        self,
        root: str | Path,
        csv_path: str | Path | None = None,
        image_size: tuple[int, int] = (64, 64),
        train: bool = True,
    ) -> None:
        self.root = Path(root)
        self.samples = discover_gtsrb_samples(self.root, csv_path)
        if not self.samples:
            raise FileNotFoundError(
                f"No GTSRB samples found under {self.root}. Expected Train.csv or class folders."
            )
        self.transform = image_classifier_transforms(image_size=image_size, train=train)
        self.classes = GTSRB_CLASSES

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        image_path, label = self.samples[index]
        image = Image.open(image_path).convert("RGB")
        return {
            "image": self.transform(image),
            "label": label,
            "path": str(image_path),
        }

