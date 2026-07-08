from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
from models.object_detector import build_detector
from pipeline.tracker import CentroidTracker
from utils.config import device_summary, get_device, load_config
from utils.io import ensure_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export detector tracks as trajectory training CSV.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="data/processed/trajectories.csv")
    parser.add_argument("--detector", choices=["yolo", "fasterrcnn"], default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    device_obj = get_device(
        config["project"].get("device", "cuda"),
        require_gpu=bool(config["project"].get("require_gpu", False)),
    )
    device = str(device_obj)
    print(f"Using device: {device_summary(device_obj)}")
    detector_cfg = dict(config["models"]["detector"])
    if args.detector:
        detector_cfg["backend"] = args.detector
    detector = build_detector(detector_cfg, device=device)
    tracker = CentroidTracker()

    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        raise FileNotFoundError(args.input)
    ensure_dir(Path(args.output).parent)
    with Path(args.output).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["track_id", "frame", "x", "y", "label"])
        writer.writeheader()
        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1
            detections = tracker.update(detector.predict(frame))
            for detection in detections:
                if detection.track_id is None:
                    continue
                x, y = detection.center
                writer.writerow(
                    {
                        "track_id": detection.track_id,
                        "frame": frame_idx,
                        "x": x,
                        "y": y,
                        "label": detection.label,
                    }
                )
    cap.release()
    print(f"tracks exported to {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
