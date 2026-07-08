from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from data.trajectory_dataset import TrajectoryDataset
from models.trajectory_lstm import TrajectoryLSTM
from training.common import AverageMeter, build_optimizer, save_best_checkpoint
from utils.config import device_summary, get_device, load_config, seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train LSTM trajectory predictor.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--csv", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--output", default="outputs/checkpoints/trajectory_lstm_best.pt")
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

    ds_cfg = config["datasets"]["trajectories"]
    dataset = TrajectoryDataset(
        csv_path=args.csv or ds_cfg["csv"],
        sequence_length=int(ds_cfg.get("sequence_length", 8)),
        prediction_length=int(ds_cfg.get("prediction_length", 12)),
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
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model_cfg = config["models"]["trajectory"]
    model = TrajectoryLSTM(
        hidden_size=int(model_cfg.get("hidden_size", 128)),
        num_layers=int(model_cfg.get("num_layers", 2)),
    ).to(device)
    optimizer = build_optimizer(
        model.parameters(),
        learning_rate=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )
    criterion = nn.SmoothL1Loss()
    pred_len = int(ds_cfg.get("prediction_length", 12))
    epochs = args.epochs or int(config["training"]["epochs"])
    best_val = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = AverageMeter()
        for batch in tqdm(train_loader, desc=f"trajectory train {epoch}/{epochs}"):
            observed = batch["observed"].to(device)
            target = batch["target"].to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(
                observed,
                future_steps=pred_len,
                teacher_forcing=target,
                teacher_forcing_ratio=0.35,
            )
            loss = criterion(pred, target)
            loss.backward()
            optimizer.step()
            train_loss.update(float(loss.detach().cpu()), observed.size(0))

        model.eval()
        val_loss = AverageMeter()
        with torch.inference_mode():
            for batch in tqdm(val_loader, desc=f"trajectory val {epoch}/{epochs}"):
                observed = batch["observed"].to(device)
                target = batch["target"].to(device)
                pred = model(observed, future_steps=pred_len)
                loss = criterion(pred, target)
                val_loss.update(float(loss.detach().cpu()), observed.size(0))
        print(f"epoch={epoch} train_loss={train_loss.avg:.5f} val_loss={val_loss.avg:.5f}")
        if val_loss.avg < best_val:
            best_val = val_loss.avg
            save_best_checkpoint(model, optimizer, epoch, "val_loss", best_val, Path(args.output))


if __name__ == "__main__":
    main()
