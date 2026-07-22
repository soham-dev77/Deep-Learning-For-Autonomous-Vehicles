from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights, fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from tqdm import tqdm

from data.coco_detection import CocoDetectionDataset, detection_collate
from data.kitti_detection import KittiDetectionDataset
from training.common import AverageMeter, build_optimizer, save_best_checkpoint
from utils.config import (
    assert_torchvision_cuda_ops,
    device_summary,
    get_device,
    load_config,
    seed_everything,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train object detector with YOLO or Faster R-CNN.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--backend", choices=["yolo", "fasterrcnn"], default=None)
    parser.add_argument("--dataset", choices=["coco", "kitti"], default="coco")
    parser.add_argument("--yolo-data", default=None, help="Ultralytics data yaml for YOLO training.")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--output", default="outputs/checkpoints/fasterrcnn_best.pt")
    return parser.parse_args()


def train_yolo(args: argparse.Namespace, config: dict) -> None:
    from ultralytics import YOLO

    device = get_device(
        config["project"].get("device", "cuda"),
        require_gpu=bool(config["project"].get("require_gpu", False)),
    )
    print(f"Using device: {device_summary(device)}")
    detector_cfg = config["models"]["detector"]
    model = YOLO(detector_cfg.get("yolo_weights", "yolov8n.pt"))
    data_yaml = args.yolo_data or "coco.yaml"
    model.train(
        data=data_yaml,
        epochs=args.epochs or int(config["training"]["epochs"]),
        batch=args.batch_size or int(config["training"]["batch_size"]),
        imgsz=640,
        device=0 if device.type == "cuda" else "cpu",
        project="runs",
        name="autodrive_yolo",
    )


def build_fasterrcnn(num_classes: int):
    weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
    model = fasterrcnn_resnet50_fpn(weights=weights)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


def train_fasterrcnn(args: argparse.Namespace, config: dict) -> None:
    seed_everything(int(config["project"]["seed"]))
    device = get_device(
        config["project"].get("device", "cuda"),
        require_gpu=bool(config["project"].get("require_gpu", False)),
    )
    print(f"Using device: {device_summary(device)}")
    if device.type == "cuda":
        assert_torchvision_cuda_ops()
    if args.dataset == "coco":
        ds_cfg = config["datasets"]["coco"]
        dataset = CocoDetectionDataset(
            image_root=ds_cfg["train_images"],
            annotation_file=ds_cfg["train_annotations"],
            keep_categories=ds_cfg.get("keep_categories"),
        )
        num_classes = len(dataset.label_to_name) + 1
    else:
        ds_cfg = config["datasets"]["kitti"]
        dataset = KittiDetectionDataset(root=ds_cfg["root"], split=ds_cfg.get("split", "training"))
        num_classes = len(dataset.label_to_name) + 1

    workers = args.workers if args.workers is not None else int(config["training"]["num_workers"])
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size or int(config["training"]["batch_size"]),
        shuffle=True,
        num_workers=workers,
        collate_fn=detection_collate,
    )

    model = build_fasterrcnn(num_classes=num_classes).to(device)
    optimizer = build_optimizer(
        model.parameters(),
        learning_rate=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )
    epochs = args.epochs or int(config["training"]["epochs"])
    best_loss = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        meter = AverageMeter()
        for images, targets in tqdm(loader, desc=f"detector train {epoch}/{epochs}"):
            images = [image.to(device) for image in images]
            targets = [{key: value.to(device) for key, value in target.items()} for target in targets]
            optimizer.zero_grad(set_to_none=True)
            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())
            loss.backward()
            optimizer.step()
            meter.update(float(loss.detach().cpu()), len(images))
        print(f"epoch={epoch} train_loss={meter.avg:.4f}")
        if meter.avg < best_loss:
            best_loss = meter.avg
            save_best_checkpoint(
                model,
                optimizer,
                epoch,
                "train_loss",
                best_loss,
                Path(args.output),
                metadata={
                    "dataset": args.dataset,
                    "num_classes": num_classes,
                    "label_to_name": dataset.label_to_name,
                },
            )


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    backend = args.backend or config["models"]["detector"].get("backend", "yolo")
    if backend == "yolo":
        train_yolo(args, config)
    else:
        train_fasterrcnn(args, config)


if __name__ == "__main__":
    main()
