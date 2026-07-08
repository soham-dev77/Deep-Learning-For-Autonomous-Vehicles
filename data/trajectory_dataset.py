from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset


REQUIRED_COLUMNS = {"track_id", "frame", "x", "y"}


class TrajectoryDataset(Dataset):
    """Sequence dataset for object center trajectory prediction.

    CSV format:
        track_id,frame,x,y

    Coordinates can be pixels or normalized values. Pass image_width/image_height to normalize pixels.
    """

    def __init__(
        self,
        csv_path: str | Path,
        sequence_length: int = 8,
        prediction_length: int = 12,
        image_width: float | None = None,
        image_height: float | None = None,
    ) -> None:
        frame = pd.read_csv(csv_path)
        missing = REQUIRED_COLUMNS.difference(frame.columns)
        if missing:
            raise ValueError(f"Trajectory CSV missing columns: {sorted(missing)}")

        if image_width and image_height:
            frame = frame.copy()
            frame["x"] = frame["x"] / float(image_width)
            frame["y"] = frame["y"] / float(image_height)

        self.samples: list[tuple[torch.Tensor, torch.Tensor]] = []
        window = sequence_length + prediction_length
        for _, group in frame.sort_values(["track_id", "frame"]).groupby("track_id"):
            points = group[["x", "y"]].to_numpy(dtype="float32")
            if len(points) < window:
                continue
            for start in range(0, len(points) - window + 1):
                obs = torch.from_numpy(points[start : start + sequence_length])
                target = torch.from_numpy(points[start + sequence_length : start + window])
                self.samples.append((obs, target))

        if not self.samples:
            raise ValueError(
                f"No trajectory windows built from {csv_path}; need tracks with at least {window} rows."
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        obs, target = self.samples[index]
        return {"observed": obs, "target": target}

