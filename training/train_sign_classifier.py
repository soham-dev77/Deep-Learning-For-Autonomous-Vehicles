from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from data.gtsrb_dataset import GTSRBDataset
from models.traffic_sign_cnn import build_sign_model
from training.common import AverageMeter, build_optimizer, save_best_checkpoint
from utils.config import device_summary, get_device, load_config, seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train GTSRB traffic sign classifier.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--architecture", default=None, choices=["cnn", "resnet18", "resnet34"])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--output", default="outputs/checkpoints/gtsrb_resnet_best.pt")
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

    dataset_cfg = config["datasets"]["gtsrb"]
    full_dataset = GTSRBDataset(
        root=dataset_cfg["root"],
        image_size=tuple(dataset_cfg.get("image_size", [64, 64])),
        train=True,
    )
    val_fraction = float(config["training"].get("val_fraction", 0.15))
    val_count = max(1, int(len(full_dataset) * val_fraction))
    train_count = len(full_dataset) - val_count
    train_ds, val_ds = random_split(
        full_dataset,
        [train_count, val_count],
        generator=torch.Generator().manual_seed(int(config["project"]["seed"])),
    )

    batch_size = args.batch_size or int(config["training"]["batch_size"])
    workers = args.workers if args.workers is not None else int(config["training"]["num_workers"])
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=workers)

    architecture = args.architecture or config["models"]["sign"].get("architecture", "resnet18")
    model = build_sign_model(architecture=architecture, num_classes=43, pretrained=True).to(device)
    optimizer = build_optimizer(
        model.parameters(),
        learning_rate=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    scaler = torch.cuda.amp.GradScaler(enabled=bool(config["project"].get("mixed_precision", True)))
    epochs = args.epochs or int(config["training"]["epochs"])
    best_acc = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = AverageMeter()
        for batch in tqdm(train_loader, desc=f"sign train {epoch}/{epochs}"):
            images = batch["image"].to(device)
            labels = batch["label"].to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=scaler.is_enabled()):
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss.update(float(loss.detach().cpu()), images.size(0))

        model.eval()
        correct = 0
        total = 0
        with torch.inference_mode():
            for batch in tqdm(val_loader, desc=f"sign val {epoch}/{epochs}"):
                images = batch["image"].to(device)
                labels = batch["label"].to(device)
                predictions = model(images).argmax(dim=1)
                correct += int((predictions == labels).sum().detach().cpu())
                total += labels.numel()
        accuracy = correct / max(1, total)
        print(f"epoch={epoch} train_loss={train_loss.avg:.4f} val_acc={accuracy:.4f}")
        if accuracy > best_acc:
            best_acc = accuracy
            save_best_checkpoint(model, optimizer, epoch, "val_acc", best_acc, Path(args.output))


if __name__ == "__main__":
    main()
