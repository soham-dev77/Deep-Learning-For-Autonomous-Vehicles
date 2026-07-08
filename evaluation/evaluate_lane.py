from __future__ import annotations

import argparse

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.tusimple_dataset import TuSimpleLaneDataset
from evaluation.metrics import binary_iou, dice_score_from_logits
from models.unet import UNet
from utils.config import get_device, load_config
from utils.io import load_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate U-Net lane segmentation.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    config = load_config(args.config)
    device = get_device(
        config["project"].get("device", "cuda"),
        require_gpu=bool(config["project"].get("require_gpu", False)),
    )
    ds_cfg = config["datasets"]["tusimple"]
    dataset = TuSimpleLaneDataset(
        root=ds_cfg["root"],
        labels_glob=ds_cfg.get("labels_glob", "label_data*.json"),
        image_size=tuple(ds_cfg.get("image_size", [288, 512])),
        lane_width_px=int(ds_cfg.get("lane_width_px", 8)),
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    model = UNet(base_channels=32).to(device)
    checkpoint = load_checkpoint(args.checkpoint or config["models"]["lane"]["checkpoint"], device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    ious: list[float] = []
    dices: list[float] = []
    with torch.inference_mode():
        for batch in tqdm(loader, desc="lane eval"):
            logits = model(batch["image"].to(device))
            masks = batch["mask"].to(device)
            ious.append(binary_iou(logits, masks))
            dices.append(dice_score_from_logits(logits, masks))
    print(f"mean_iou={sum(ious) / len(ious):.4f} mean_dice={sum(dices) / len(dices):.4f}")


if __name__ == "__main__":
    main()
