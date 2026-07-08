from __future__ import annotations

import argparse
import shutil
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import yaml
from tqdm import tqdm

from data.kitti_detection import KITTI_CLASSES, parse_kitti_label_file
from utils.io import ensure_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert KITTI detection labels to YOLO txt format.")
    parser.add_argument("--kitti-root", default="data/raw/kitti")
    parser.add_argument("--output", default="data/processed/kitti_yolo")
    parser.add_argument("--copy-images", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.kitti_root)
    base = root / "training"
    image_dir = base / "image_2"
    label_dir = base / "label_2"
    out = Path(args.output)
    images_out = ensure_dir(out / "images" / "train")
    labels_out = ensure_dir(out / "labels" / "train")
    class_to_idx = {name: idx for idx, name in enumerate(KITTI_CLASSES)}

    for image_path in tqdm(sorted(image_dir.glob("*.png")), desc="kitti -> yolo"):
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        height, width = image.shape[:2]
        rows: list[str] = []
        for item in parse_kitti_label_file(label_dir / f"{image_path.stem}.txt"):
            class_idx = class_to_idx.get(item["type"])
            if class_idx is None:
                continue
            x1, y1, x2, y2 = item["bbox"]
            cx = ((x1 + x2) / 2.0) / width
            cy = ((y1 + y2) / 2.0) / height
            bw = (x2 - x1) / width
            bh = (y2 - y1) / height
            rows.append(f"{class_idx} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        (labels_out / f"{image_path.stem}.txt").write_text("\n".join(rows), encoding="utf-8")
        if args.copy_images:
            shutil.copy2(image_path, images_out / image_path.name)

    data_yaml = {
        "path": str(out.resolve()),
        "train": "images/train",
        "val": "images/train",
        "names": {idx: name for idx, name in enumerate(KITTI_CLASSES)},
    }
    with (out / "kitti.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(data_yaml, handle, sort_keys=False)
    print(f"wrote {out / 'kitti.yaml'}")
    if not args.copy_images:
        print("Labels were converted. Re-run with --copy-images or point YOLO image paths at KITTI images.")


if __name__ == "__main__":
    main()
