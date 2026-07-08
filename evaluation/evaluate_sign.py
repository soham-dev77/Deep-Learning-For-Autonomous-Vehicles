from __future__ import annotations

import argparse

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.gtsrb_dataset import GTSRBDataset
from models.traffic_sign_cnn import build_sign_model
from utils.config import get_device, load_config
from utils.io import load_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate GTSRB traffic sign classifier.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--architecture", default=None, choices=["cnn", "resnet18", "resnet34"])
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    config = load_config(args.config)
    device = get_device(
        config["project"].get("device", "cuda"),
        require_gpu=bool(config["project"].get("require_gpu", False)),
    )
    ds_cfg = config["datasets"]["gtsrb"]
    dataset = GTSRBDataset(
        root=ds_cfg["root"],
        image_size=tuple(ds_cfg.get("image_size", [64, 64])),
        train=False,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    architecture = args.architecture or config["models"]["sign"].get("architecture", "resnet18")
    model = build_sign_model(architecture=architecture, num_classes=43, pretrained=False).to(device)
    checkpoint = load_checkpoint(args.checkpoint or config["models"]["sign"]["checkpoint"], device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    correct = 0
    total = 0
    with torch.inference_mode():
        for batch in tqdm(loader, desc="sign eval"):
            logits = model(batch["image"].to(device))
            labels = batch["label"].to(device)
            correct += int((logits.argmax(dim=1) == labels).sum().detach().cpu())
            total += labels.numel()
    print(f"accuracy={correct / max(1, total):.4f}")


if __name__ == "__main__":
    main()
