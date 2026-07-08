from __future__ import annotations

import argparse

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.trajectory_dataset import TrajectoryDataset
from evaluation.metrics import center_ade
from models.trajectory_lstm import TrajectoryLSTM
from utils.config import get_device, load_config
from utils.io import load_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trajectory LSTM.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--csv", default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    config = load_config(args.config)
    device = get_device(
        config["project"].get("device", "cuda"),
        require_gpu=bool(config["project"].get("require_gpu", False)),
    )
    ds_cfg = config["datasets"]["trajectories"]
    dataset = TrajectoryDataset(
        csv_path=args.csv or ds_cfg["csv"],
        sequence_length=int(ds_cfg.get("sequence_length", 8)),
        prediction_length=int(ds_cfg.get("prediction_length", 12)),
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    model_cfg = config["models"]["trajectory"]
    model = TrajectoryLSTM(
        hidden_size=int(model_cfg.get("hidden_size", 128)),
        num_layers=int(model_cfg.get("num_layers", 2)),
    ).to(device)
    checkpoint = load_checkpoint(args.checkpoint or config["models"]["trajectory"]["checkpoint"], device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    ade_values: list[float] = []
    pred_len = int(ds_cfg.get("prediction_length", 12))
    with torch.inference_mode():
        for batch in tqdm(loader, desc="trajectory eval"):
            observed = batch["observed"].to(device)
            target = batch["target"].to(device)
            pred = model(observed, future_steps=pred_len)
            ade_values.append(center_ade(pred, target))
    print(f"ade={sum(ade_values) / len(ade_values):.5f}")


if __name__ == "__main__":
    main()
