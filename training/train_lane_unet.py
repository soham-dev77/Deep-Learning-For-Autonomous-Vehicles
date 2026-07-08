from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from data.tusimple_dataset import TuSimpleLaneDataset
from evaluation.metrics import binary_iou, dice_score_from_logits
from models.unet import UNet, dice_loss_with_logits
from training.common import AverageMeter, build_optimizer, save_best_checkpoint
from utils.config import device_summary, get_device, load_config, seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train U-Net lane segmentation on TuSimple.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--output", default="outputs/checkpoints/lane_unet_best.pt")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    seed_everything(int(config["project"]["seed"]))
    device = get_device(
        config["project"].get("device", "cuda"),
        require_gpu=bool(config["project"].get("require_gpu", False)),
    )
    print(f"Using device: {device_summary(device)}")

    dataset_cfg = config["datasets"]["tusimple"]
    dataset = TuSimpleLaneDataset(
        root=dataset_cfg["root"],
        labels_glob=dataset_cfg.get("labels_glob", "label_data*.json"),
        image_size=tuple(dataset_cfg.get("image_size", [288, 512])),
        lane_width_px=int(dataset_cfg.get("lane_width_px", 8)),
    )
    val_fraction = float(config["training"].get("val_fraction", 0.15))
    val_count = max(1, int(len(dataset) * val_fraction))
    train_count = len(dataset) - val_count
    train_ds, val_ds = random_split(
        dataset,
        [train_count, val_count],
        generator=torch.Generator().manual_seed(int(config["project"]["seed"])),
    )

    batch_size = args.batch_size or int(config["training"]["batch_size"])
    workers = args.workers if args.workers is not None else int(config["training"]["num_workers"])
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=workers)

    model = UNet(base_channels=32).to(device)
    optimizer = build_optimizer(
        model.parameters(),
        learning_rate=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )
    bce = nn.BCEWithLogitsLoss()
    scaler = torch.cuda.amp.GradScaler(enabled=bool(config["project"].get("mixed_precision", True)))
    best_iou = 0.0
    epochs = args.epochs or int(config["training"]["epochs"])

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = AverageMeter()
        for batch in tqdm(train_loader, desc=f"lane train {epoch}/{epochs}"):
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=scaler.is_enabled()):
                logits = model(images)
                loss = bce(logits, masks) + dice_loss_with_logits(logits, masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss.update(float(loss.detach().cpu()), images.size(0))

        model.eval()
        val_iou = AverageMeter()
        val_dice = AverageMeter()
        with torch.inference_mode():
            for batch in tqdm(val_loader, desc=f"lane val {epoch}/{epochs}"):
                images = batch["image"].to(device)
                masks = batch["mask"].to(device)
                logits = model(images)
                val_iou.update(binary_iou(logits, masks), images.size(0))
                val_dice.update(dice_score_from_logits(logits, masks), images.size(0))

        print(
            f"epoch={epoch} train_loss={train_loss.avg:.4f} "
            f"val_iou={val_iou.avg:.4f} val_dice={val_dice.avg:.4f}"
        )
        if val_iou.avg > best_iou:
            best_iou = val_iou.avg
            save_best_checkpoint(model, optimizer, epoch, "val_iou", best_iou, Path(args.output))


if __name__ == "__main__":
    main()
