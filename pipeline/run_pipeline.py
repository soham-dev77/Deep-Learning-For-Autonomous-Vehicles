from __future__ import annotations

import argparse
from pathlib import Path

import cv2
from decision.logic import DecisionEngine
from models.object_detector import build_detector
from pipeline.perception import LaneSegmenter, TrafficSignRecognizer, TrajectoryPredictor
from pipeline.tracker import CentroidTracker
from utils.config import device_summary, get_device, load_config
from utils.io import ensure_dir
from visualization.audio import SoundAlert
from visualization.overlays import render_frame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the integrated autonomous-driving video pipeline.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--input", default=None, help="Path to input video.")
    parser.add_argument("--output", default=None, help="Path to annotated output video.")
    parser.add_argument("--display", action="store_true", help="Show live OpenCV preview window.")
    parser.add_argument("--no-audio", action="store_true", help="Disable laptop speaker alerts.")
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
    pipeline_cfg = config["pipeline"]

    input_video = args.input or pipeline_cfg.get("input_video")
    if not input_video:
        raise ValueError("Pass --input path/to/video.mp4 or set pipeline.input_video in config.")
    output_video = args.output or pipeline_cfg.get("output_video", "outputs/videos/annotated_drive.mp4")
    ensure_dir(Path(output_video).parent)

    detector_cfg = dict(config["models"]["detector"])
    if args.detector:
        detector_cfg["backend"] = args.detector
    detector = build_detector(detector_cfg, device=device)

    lane_cfg = config["models"]["lane"]
    tusimple_cfg = config["datasets"]["tusimple"]
    lane_segmenter = LaneSegmenter(
        checkpoint=lane_cfg.get("checkpoint"),
        image_size=tuple(tusimple_cfg.get("image_size", [288, 512])),
        threshold=float(lane_cfg.get("threshold", 0.5)),
        device=device,
        use_classical_fallback=bool(pipeline_cfg.get("use_classical_lane_fallback", True)),
    )
    sign_cfg = config["models"]["sign"]
    gtsrb_cfg = config["datasets"]["gtsrb"]
    sign_recognizer = TrafficSignRecognizer(
        checkpoint=sign_cfg.get("checkpoint"),
        architecture=sign_cfg.get("architecture", "resnet18"),
        image_size=tuple(gtsrb_cfg.get("image_size", [64, 64])),
        confidence_threshold=float(sign_cfg.get("confidence_threshold", 0.75)),
        device=device,
        use_color_candidates=bool(pipeline_cfg.get("use_sign_color_candidates", True)),
    )

    trajectory_cfg = config["models"]["trajectory"]
    trajectory_ds_cfg = config["datasets"]["trajectories"]
    tracker = CentroidTracker()
    trajectory_predictor = TrajectoryPredictor(
        checkpoint=trajectory_cfg.get("checkpoint"),
        sequence_length=int(trajectory_ds_cfg.get("sequence_length", 8)),
        prediction_length=int(trajectory_ds_cfg.get("prediction_length", 12)),
        hidden_size=int(trajectory_cfg.get("hidden_size", 128)),
        num_layers=int(trajectory_cfg.get("num_layers", 2)),
        device=device,
    )
    decision_engine = DecisionEngine(
        obstacle_labels={label.lower() for label in pipeline_cfg.get("obstacle_labels", [])}
    )
    alert = SoundAlert(cooldown_seconds=float(pipeline_cfg.get("alert_cooldown_seconds", 2.0)))

    cap = cv2.VideoCapture(str(input_video))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open input video: {input_video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(
        str(output_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    save_every = int(pipeline_cfg.get("save_every_n_frames", 0) or 0)
    frame_dir = ensure_dir(config["paths"].get("frames", "outputs/frames"))
    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1
            lane = lane_segmenter.predict(frame)
            detections = detector.predict(frame)
            detections = tracker.update(detections)
            signs = sign_recognizer.predict(frame)
            trajectories = trajectory_predictor.predict(tracker.histories(), tracker.labels())
            decision = decision_engine.decide(lane, detections, signs, trajectories)
            if decision.alert and not args.no_audio:
                alert.beep()
            annotated = render_frame(frame, lane, detections, signs, trajectories, decision)
            writer.write(annotated)
            if save_every and frame_idx % save_every == 0:
                cv2.imwrite(str(frame_dir / f"frame_{frame_idx:06d}.jpg"), annotated)
            if args.display or bool(pipeline_cfg.get("display", False)):
                cv2.imshow("Deep Learning for Autonomous Driving", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        writer.release()
        cv2.destroyAllWindows()
    print(f"Processed {frame_idx} frames -> {output_video}")


if __name__ == "__main__":
    main()
